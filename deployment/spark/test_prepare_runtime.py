"""Checks for release-aware Spark catalog preparation."""

import importlib.util
import json
import sys
import types
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


@pytest.fixture
def preparation_module(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    # The release helpers are supplied by the installed FIAB wheel in the container.
    for name in (
        "httpx",
        "forecastbox",
        "forecastbox.utility",
        "forecastbox.utility.git",
        "forecastbox.utility.httpx",
    ):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    sys.modules["httpx"].Client = MagicMock()  # type: ignore[attr-defined]
    sys.modules["forecastbox.utility.git"].get_all_repo_tags = MagicMock()  # type: ignore[attr-defined]
    sys.modules["forecastbox.utility.git"].get_highest_tag = MagicMock()  # type: ignore[attr-defined]
    sys.modules["forecastbox.utility.httpx"].fetch_content = MagicMock()  # type: ignore[attr-defined]
    spec = importlib.util.spec_from_file_location(
        "spark_prepare", Path(__file__).with_name("prepare.py")
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_catalog_tracks_installed_core(
    preparation_module: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    module = preparation_module
    monkeypatch.setenv("FIAB_ROOT", str(tmp_path))
    monkeypatch.setenv("FIAB_SPARK_HOME", str(tmp_path))
    monkeypatch.delenv("FIAB_SPARK_CATALOG_URL", raising=False)
    (tmp_path / "gpu-constraints.txt").write_text("torch==2.12.0a0+nv\n")
    module.get_all_repo_tags.return_value = iter(["c6.0.0.0", "c7.0.0.0", "v7.0.0"])

    def highest(tags: Iterator[str]) -> str:
        assert list(tags) == ["c7.0.0.0"]
        return "c7.0.0.0"

    module.get_highest_tag.side_effect = highest
    catalog = {
        "artifacts": {
            "sample": {
                "artifact_type": "AnemoiCheckpoint",
                "specific": {"pip_package_constraints": ["torch==2.6.0"]},
            }
        }
    }
    module.fetch_content.return_value = json.dumps(catalog).encode()
    with patch.object(
        module.importlib.metadata, "version", side_effect=["2.12.0a0+nv", "7.0.0"]
    ):
        module.prepare()
    assert (
        "/refs/tags/c7.0.0.0/install/artifacts.json"
        in module.fetch_content.call_args.args[0]
    )
    result = json.loads((tmp_path / "spark/artifacts.json").read_text())
    assert result["artifacts"]["sample"]["specific"]["pip_package_constraints"] == [
        "torch"
    ]
    assert not (tmp_path / "spark/artifacts.json.next").exists()


def test_gpu_override_rejected_before_catalog_refresh(
    preparation_module: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("FIAB_ROOT", str(tmp_path))
    monkeypatch.setenv("FIAB_SPARK_HOME", str(tmp_path))
    (tmp_path / "gpu-constraints.txt").write_text("torch==2.12.0a0+nv\n")
    with (
        patch.object(
            preparation_module.importlib.metadata, "version", return_value="2.6.0"
        ),
        pytest.raises(RuntimeError, match="overrides an NVIDIA package"),
    ):
        preparation_module.prepare()
    preparation_module.fetch_content.assert_not_called()


class TagApiError(Exception):
    def __init__(self, status_code: int) -> None:
        super().__init__(str(status_code))
        self.response = MagicMock(status_code=status_code)


@pytest.mark.parametrize("status_code", [403, 429])
def test_catalog_falls_back_to_installed_release(
    preparation_module: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    status_code: int,
) -> None:
    module = preparation_module
    monkeypatch.setenv("FIAB_ROOT", str(tmp_path))
    monkeypatch.setenv("FIAB_SPARK_HOME", str(tmp_path))
    monkeypatch.delenv("FIAB_SPARK_CATALOG_URL", raising=False)
    monkeypatch.setattr(module.httpx, "HTTPStatusError", TagApiError, raising=False)
    (tmp_path / "gpu-constraints.txt").write_text("torch==2.12.0a0+nv\n")
    module.get_all_repo_tags.side_effect = TagApiError(status_code)
    module.fetch_content.return_value = b'{"artifacts": {}}'
    with patch.object(
        module.importlib.metadata,
        "version",
        side_effect=["2.12.0a0+nv", "7.0.0", "7.0.0"],
    ):
        module.prepare()
    assert module.fetch_content.call_args.args[0].endswith(
        "/refs/tags/v7.0.0/install/artifacts.json"
    )


def test_explicit_catalog_does_not_fall_back(
    preparation_module: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    module = preparation_module
    monkeypatch.setenv("FIAB_ROOT", str(tmp_path))
    monkeypatch.setenv("FIAB_SPARK_HOME", str(tmp_path))
    monkeypatch.setenv(
        "FIAB_SPARK_CATALOG_URL", "https://example.com/${TAG}/catalog.json"
    )
    monkeypatch.setattr(module.httpx, "HTTPStatusError", TagApiError, raising=False)
    (tmp_path / "gpu-constraints.txt").write_text("")
    module.get_all_repo_tags.side_effect = TagApiError(403)
    with (
        patch.object(module.importlib.metadata, "version", return_value="7.0.0"),
        pytest.raises(TagApiError),
    ):
        module.prepare()
    module.fetch_content.assert_not_called()
