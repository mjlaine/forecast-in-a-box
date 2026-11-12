"""Adapt checkpoint GPU requirements for the Spark container's installed packages."""

import json
import sys
from pathlib import Path
from urllib.parse import unquote, urlparse

from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import canonicalize_name, parse_wheel_filename


def adapt_requirement(requirement: str) -> str:
    """Remove Torch and Flash Attention pins and platform-specific wheel URLs."""
    try:
        name = canonicalize_name(Requirement(requirement).name)
    except InvalidRequirement:
        filename = unquote(Path(urlparse(requirement).path).name)
        if not filename.endswith(".whl"):
            return requirement
        name = canonicalize_name(parse_wheel_filename(filename)[0])
    if name in {"torch", "flash-attn"}:
        return name
    return requirement


def prepare_catalog(source: Path, target: Path) -> None:
    """Write a catalog with container-compatible GPU package requirements."""
    catalog = json.loads(source.read_text())
    for artifact in catalog["artifacts"].values():
        if artifact["artifact_type"] != "AnemoiCheckpoint":
            continue
        specific = artifact["specific"]
        specific["pip_package_constraints"] = [
            adapt_requirement(req) for req in specific["pip_package_constraints"]
        ]
    target.write_text(json.dumps(catalog, indent=2) + "\n")


if __name__ == "__main__":
    prepare_catalog(Path(sys.argv[1]), Path(sys.argv[2]))
