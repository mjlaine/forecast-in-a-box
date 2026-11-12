"""Install Cascade worker dependencies using inherited NVIDIA packages."""

import importlib.metadata
import json
import os
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

import tomllib
from packaging.utils import canonicalize_name


def lock_requirements(source: Path) -> str:
    """Render registry packages from a pylock file as hashed pip requirements."""
    lock = tomllib.loads(source.read_text())
    if lock.get("lock-version") != "1.0":
        raise ValueError("Unsupported Spark pylock version")
    lines: list[str] = []
    for package in lock["packages"]:
        if "version" not in package or any(
            key in package for key in ("vcs", "directory", "archive")
        ):
            raise ValueError(f"Unsupported Spark lock source: {package['name']}")
        artifacts = [
            *package.get("wheels", []),
            *([package["sdist"]] if "sdist" in package else []),
        ]
        hashes = sorted(
            {
                artifact["hashes"]["sha256"]
                for artifact in artifacts
                if "sha256" in artifact.get("hashes", {})
            }
        )
        if not hashes:
            raise ValueError(f"Missing SHA256 hashes for {package['name']}")
        marker = f" ; {package['marker']}" if package.get("marker") else ""
        lines.append(
            f"{package['name']}=={package['version']}{marker} "
            + " ".join(f"--hash=sha256:{digest}" for digest in hashes)
        )
    return "\n".join(lines) + "\n"


def snapshot_gpu_constraints(target: Path) -> None:
    """Record the image's installed GPU distribution versions."""
    target.write_text(
        "".join(
            f"{name}=={importlib.metadata.version(name)}\n"
            for name in ("torch", "flash-attn", "triton")
        )
    )


def pip_arguments(arguments: list[str]) -> tuple[str, list[str]]:
    """Translate Cascade's uv install arguments to pip arguments."""
    python = (
        str(Path(os.environ["VIRTUAL_ENV"]) / "bin/python")
        if os.environ.get("VIRTUAL_ENV")
        else sys.executable
    )
    result: list[str] = []
    index = 0
    while index < len(arguments):
        argument = arguments[index]
        if argument == "--python":
            python = arguments[index + 1]
            index += 2
        elif argument == "--prerelease" and arguments[index + 1] == "explicit":
            index += 2
        elif argument == "--offline":
            result.append("--no-index")
            index += 1
        elif argument.startswith("-e "):
            result.extend(shlex.split(argument))
            index += 1
        else:
            result.append(argument)
            index += 1
    return python, result


def install(arguments: list[str], constraints: Path) -> int:
    """Run pip in the worker and emit installed versions in Cascade's expected format."""
    python, requirements = pip_arguments(arguments)
    with tempfile.TemporaryDirectory(prefix="fiab-pip-report-") as report_dir:
        report = Path(report_dir) / "report.json"
        for index, argument in enumerate(requirements):
            if (
                index
                and requirements[index - 1] in {"-r", "--requirements"}
                and argument.endswith("pylock.toml")
            ):
                converted = Path(report_dir) / "requirements.txt"
                converted.write_text(lock_requirements(Path(argument)))
                requirements[index] = str(converted)
                requirements.extend(["--require-hashes", "--no-deps"])
                break
        result = subprocess.run(
            [
                python,
                "-m",
                "pip",
                "install",
                "--constraint",
                str(constraints),
                "--report",
                str(report),
                *requirements,
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        # Cascade treats stderr as installer output, including on failures.
        print(result.stdout, file=sys.stderr, end="")
        print(result.stderr, file=sys.stderr, end="")
        if result.returncode == 0:
            for distribution in json.loads(report.read_text())["install"]:
                metadata = distribution["metadata"]
                name = canonicalize_name(metadata["name"])
                download = distribution.get("download_info", {})
                source = (
                    f" (from {download['url']})"
                    if download.get("dir_info", {}).get("editable")
                    else ""
                )
                print(f" + {name}=={metadata['version']}{source}", file=sys.stderr)
        return result.returncode


if __name__ == "__main__":
    if sys.argv[1] == "--snapshot":
        snapshot_gpu_constraints(Path(sys.argv[2]))
    else:
        sys.exit(
            install(
                sys.argv[1:],
                Path(os.environ["FIAB_SPARK_HOME"]) / "gpu-constraints.txt",
            )
        )
