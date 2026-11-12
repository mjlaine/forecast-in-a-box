"""Checks for the Spark worker installer adapter."""

import json
from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import patch

import pytest
from worker_install import (
    install,
    lock_requirements,
    pip_arguments,
    snapshot_gpu_constraints,
)


def test_worker_arguments() -> None:
    with patch.dict("os.environ", {"VIRTUAL_ENV": "/tmp/cascade_worker_venv_test"}):
        python, args = pip_arguments(
            ["--prerelease", "explicit", "--offline", "-e /opt/plugin", "torch"]
        )
    assert python == "/tmp/cascade_worker_venv_test/bin/python"
    assert args == ["--no-index", "-e", "/opt/plugin", "torch"]
    assert (
        pip_arguments(["--python", "/worker/bin/python", "package"])[0]
        == "/worker/bin/python"
    )


def test_gpu_snapshot(tmp_path: Path) -> None:
    target = tmp_path / "constraints.txt"
    with patch(
        "worker_install.importlib.metadata.version",
        side_effect=["2.12.0a0+nv", "2.8.3", "3.6.0"],
    ):
        snapshot_gpu_constraints(target)
    assert (
        target.read_text() == "torch==2.12.0a0+nv\nflash-attn==2.8.3\ntriton==3.6.0\n"
    )


def test_installed_versions_reported_to_cascade(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def fake_run(command: list[str], **kwargs: object) -> CompletedProcess[str]:
        report = Path(command[command.index("--report") + 1])
        report.write_text(
            json.dumps(
                {
                    "install": [
                        {
                            "metadata": {"name": "Example", "version": "1.2"},
                            "download_info": {
                                "url": "file:///opt/example",
                                "dir_info": {"editable": True},
                            },
                        }
                    ]
                }
            )
        )
        assert command[:4] == ["/worker/bin/python", "-m", "pip", "install"]
        assert str(tmp_path / "constraints.txt") in command
        return CompletedProcess(command, 0, stdout="Installed example\n", stderr="")

    with patch("worker_install.subprocess.run", side_effect=fake_run):
        assert (
            install(
                ["--python", "/worker/bin/python", "example"],
                tmp_path / "constraints.txt",
            )
            == 0
        )
    assert " + example==1.2 (from file:///opt/example)" in capsys.readouterr().err


def test_install_failure_preserves_stderr(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with patch(
        "worker_install.subprocess.run",
        return_value=CompletedProcess([], 1, stdout="", stderr="GPU conflict"),
    ):
        assert install(["example"], tmp_path / "constraints.txt") == 1
    assert "GPU conflict" in capsys.readouterr().err


def test_release_lock_preserves_versions_markers_and_hashes(tmp_path: Path) -> None:
    source = Path(__file__).parents[2] / "install/pylock.toml"
    requirements = lock_requirements(source)
    assert "numpy==2.4.3 ; " in requirements
    assert "--hash=sha256:" in requirements
    assert "torch==" not in requirements
    target = tmp_path / "pylock.toml"
    target.write_text(
        'lock-version="1.0"\n[[packages]]\nname="unsafe"\nversion="1.0"\n'
    )
    with pytest.raises(ValueError, match="Missing SHA256 hashes"):
        lock_requirements(target)
