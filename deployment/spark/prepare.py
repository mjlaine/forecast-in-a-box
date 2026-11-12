#!/usr/bin/env python
"""Refresh the Spark artifact catalog in the active FIAB environment."""

import importlib.metadata
import os
import sys
from pathlib import Path

import httpx
from forecastbox.utility.git import get_all_repo_tags, get_highest_tag
from forecastbox.utility.httpx import fetch_content
from packaging.requirements import Requirement
from prepare_catalog import prepare_catalog


def prepare() -> None:
    root = Path(os.environ["FIAB_ROOT"]) / "spark"
    root.mkdir(parents=True, exist_ok=True)
    constraints = Path(os.environ["FIAB_SPARK_HOME"]) / "gpu-constraints.txt"
    for line in constraints.read_text().splitlines():
        requirement = Requirement(line)
        installed = importlib.metadata.version(requirement.name)
        if installed not in requirement.specifier:
            raise RuntimeError(
                f"The FIAB environment overrides an NVIDIA package: {requirement.name}=={installed}"
            )

    source_url = os.environ.get("FIAB_SPARK_CATALOG_URL") or (
        "https://raw.githubusercontent.com/ecmwf/forecast-in-a-box/refs/tags/${TAG}/install/artifacts.json"
    )
    with httpx.Client(follow_redirects=True, timeout=30) as client:
        if "${TAG}" in source_url:
            core = importlib.metadata.version("fiab-core")
            try:
                tag = get_highest_tag(
                    tag
                    for tag in get_all_repo_tags(client)
                    if tag.startswith(f"c{core}")
                )
                source_url = source_url.replace("${TAG}", tag)
            except httpx.HTTPStatusError as error:
                if error.response.status_code not in (403, 429) or os.environ.get(
                    "FIAB_SPARK_CATALOG_URL"
                ):
                    raise
                release = importlib.metadata.version("forecast-in-a-box")
                source_url = f"https://raw.githubusercontent.com/ecmwf/forecast-in-a-box/refs/tags/v{release}/install/artifacts.json"
                print(
                    f"GitHub tag API rate-limited; using the installed FIAB v{release} catalog",
                    file=sys.stderr,
                )
        source = root / "upstream-artifacts.json"
        source.write_bytes(fetch_content(source_url, client))
    target = root / "artifacts.json"
    temporary = target.with_suffix(".json.next")
    prepare_catalog(source, temporary)
    temporary.replace(target)
    print(f"Spark artifact catalog: {source_url}")


if __name__ == "__main__":
    prepare()
