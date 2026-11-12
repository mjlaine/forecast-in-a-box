"""Checks for the Spark deployment's checkpoint dependency adaptation."""

import json
from pathlib import Path

from prepare_catalog import adapt_requirement, prepare_catalog


def test_gpu_requirements() -> None:
    assert adapt_requirement("torch==2.6.0") == "torch"
    assert adapt_requirement("flash_attn==2.7.4") == "flash-attn"
    assert (
        adapt_requirement(
            "https://example.com/flash_attn-2.7.4-cp310-cp310-linux_x86_64.whl"
        )
        == "flash-attn"
    )
    assert adapt_requirement("anemoi-models==0.6.0") == "anemoi-models==0.6.0"
    assert (
        adapt_requirement("https://example.com/other-1.0-py3-none-any.whl")
        == "https://example.com/other-1.0-py3-none-any.whl"
    )


def test_catalog_preserves_checkpoint_metadata(tmp_path: Path) -> None:
    source = Path(__file__).parents[2] / "install/artifacts.json"
    target = tmp_path / "artifacts.json"
    prepare_catalog(source, target)
    original = json.loads(source.read_text())
    adapted = json.loads(target.read_text())
    assert adapted["artifacts"].keys() == original["artifacts"].keys()
    for artifact_id, artifact in adapted["artifacts"].items():
        old = original["artifacts"][artifact_id]
        if artifact["artifact_type"] != "AnemoiCheckpoint":
            assert artifact == old
            continue
        requirements = artifact["specific"].pop("pip_package_constraints")
        old_requirements = old["specific"].pop("pip_package_constraints")
        assert requirements == [adapt_requirement(req) for req in old_requirements]
        assert artifact == old
