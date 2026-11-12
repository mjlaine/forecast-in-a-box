"""Integration checks for launcher environment selection and the Spark uv adapter."""

import os
import subprocess
from pathlib import Path

import pytest

REPOSITORY = Path(__file__).parents[2]
LAUNCHER = REPOSITORY / "scripts/fiab.sh"


def executable(path: Path, body: str) -> Path:
    path.write_text("#!/bin/bash\nset -eu\n" + body)
    path.chmod(0o755)
    return path


@pytest.fixture
def launcher_environment(tmp_path: Path) -> dict[str, str]:
    binary = tmp_path / "bin"
    binary.mkdir()
    root = tmp_path / "fiab"
    root.mkdir()
    for name, contents in {
        "release": "v7.0.0\n",
        "pylock.toml": "",
        "pylock.toml.timestamp": "1:7.0.0\n",
        "config.toml": "",
    }.items():
        (root / name).write_text(contents)
    executable(
        binary / "uv",
        """printf 'uv %s\\n' "$*" >> "$CALLS"
if [ "$1" = venv ]; then
    for destination; do :; done
    mkdir -p "$destination/bin"
    printf 'export VIRTUAL_ENV=%q\\n' "$destination" > "$destination/bin/activate"
fi
""",
    )
    executable(binary / "curl", 'echo "unexpected curl" >&2; exit 99\n')
    executable(
        binary / "python",
        """if [ "${1:-}" = -c ]; then
    echo "$MOCK_PYTHON"
else
    printf 'python %s\\n' "$*" >> "$CALLS"
fi
""",
    )
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("FIAB_", "UV_"))
    }
    environment.update(
        PATH=f"{binary}:/usr/bin:/bin",
        FIAB_ROOT=str(root),
        CALLS=str(tmp_path / "calls"),
        MOCK_PYTHON=str(binary / "python"),
    )
    return environment


def test_default_launcher_uses_managed_python(
    launcher_environment: dict[str, str],
) -> None:
    subprocess.run(["bash", str(LAUNCHER), "run"], env=launcher_environment, check=True)
    calls = Path(launcher_environment["CALLS"]).read_text()
    assert "python install --python-preference only-managed 3.12.7" in calls
    assert "venv -p python3.12.7 --python-preference only-managed" in calls
    assert "--system-site-packages" not in calls
    assert "python -m forecastbox.entrypoint.main" in calls


def test_external_python_setup_and_installer_updates(
    launcher_environment: dict[str, str], tmp_path: Path
) -> None:
    hook = executable(tmp_path / "setup", 'echo "setup $VIRTUAL_ENV" >> "$CALLS"\n')
    launcher_environment.update(
        FIAB_PYTHON=launcher_environment["MOCK_PYTHON"],
        FIAB_SYSTEM_SITE_PACKAGES="true",
        FIAB_ENV_SETUP=str(hook),
        FIAB_UPDATE_LAUNCHER="false",
    )
    subprocess.run(["bash", str(LAUNCHER), "run"], env=launcher_environment, check=True)
    calls = Path(launcher_environment["CALLS"]).read_text()
    assert "uv python" not in calls
    assert (
        f"venv -p {launcher_environment['MOCK_PYTHON']} --python-preference only-system --system-site-packages"
        in calls
    )
    assert (
        calls.index("forecast-in-a-box==7.0.0")
        < calls.index("setup ")
        < calls.index("forecastbox.entrypoint.main")
    )
    Path(launcher_environment["CALLS"]).write_text("")
    subprocess.run(["bash", str(LAUNCHER), "run"], env=launcher_environment, check=True)
    calls = Path(launcher_environment["CALLS"]).read_text()
    assert "uv pip install" not in calls
    assert "setup " in calls


def test_packaged_launcher_is_preserved(launcher_environment: dict[str, str]) -> None:
    script = f'set -- help; source "{LAUNCHER}"; replaceLauncher v7.0.1'
    launcher_environment["FIAB_UPDATE_LAUNCHER"] = "false"
    subprocess.run(["bash", "-c", script], env=launcher_environment, check=True)
    assert not Path(launcher_environment["CALLS"]).exists()


def test_setup_failure_stops_launch(
    launcher_environment: dict[str, str], tmp_path: Path
) -> None:
    launcher_environment["FIAB_ENV_SETUP"] = str(
        executable(tmp_path / "setup", "exit 42\n")
    )
    result = subprocess.run(
        ["bash", str(LAUNCHER), "run"], env=launcher_environment, check=False
    )
    assert result.returncode == 42
    assert (
        "forecastbox.entrypoint.main"
        not in Path(launcher_environment["CALLS"]).read_text()
    )


def test_worker_uv_routing(tmp_path: Path) -> None:
    recorder = executable(tmp_path / "recorder", 'printf "%s\\n" "$@"\n')
    environment = {
        **os.environ,
        "FIAB_REAL_UV": str(recorder),
        "FIAB_PYTHON": str(recorder),
        "FIAB_SPARK_HOME": "/spark",
    }
    adapter = str(REPOSITORY / "deployment/spark/bin/uv")

    def run(*arguments: str) -> list[str]:
        return subprocess.check_output(
            [adapter, *arguments], env=environment, text=True
        ).splitlines()

    assert run("venv", "/worker") == ["venv", "--system-site-packages", "/worker"]
    assert run("venv", "--system-site-packages", "/application") == [
        "venv",
        "--system-site-packages",
        "/application",
    ]
    assert run("pip", "install", "--python", "/application/bin/python", "example") == [
        "pip",
        "install",
        "--python",
        "/application/bin/python",
        "example",
    ]
    assert run(
        "pip",
        "install",
        "--python",
        "/tmp/cascade_worker_venv_test/bin/python",
        "torch",
    ) == [
        "/spark/worker_install.py",
        "--python",
        "/tmp/cascade_worker_venv_test/bin/python",
        "torch",
    ]
    assert run("pip", "check") == ["pip", "check"]


def test_release_discovery_falls_back_without_api(
    launcher_environment: dict[str, str],
) -> None:
    binary = Path(launcher_environment["MOCK_PYTHON"]).parent
    executable(
        binary / "curl",
        """printf 'curl %s\\n' "$*" >> "$CALLS"
case "$*" in
    *api.github.com*) exit 22 ;;
    *releases/latest*) printf 'https://github.com/ecmwf/forecast-in-a-box/releases/tag/v7.0.0' ;;
    *releases/tag/v7.0.0*) exit 0 ;;
    *) exit 99 ;;
esac
""",
    )
    script = f'set -- help; source "{LAUNCHER}"; getMostRecentRelease; checkReleaseValid v7.0.0'
    result = subprocess.run(
        ["bash", "-c", script],
        env=launcher_environment,
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout.endswith("v7.0.0\n")
    calls = Path(launcher_environment["CALLS"]).read_text()
    assert "https://github.com/ecmwf/forecast-in-a-box/releases/latest" in calls
    assert "https://github.com/ecmwf/forecast-in-a-box/releases/tag/v7.0.0" in calls


def test_first_run_marker_is_not_created_on_setup_failure(
    launcher_environment: dict[str, str], tmp_path: Path
) -> None:
    launcher_environment["FIAB_ENV_SETUP"] = str(
        executable(tmp_path / "setup", "exit 42\n")
    )
    result = subprocess.run(
        ["bash", str(LAUNCHER), "run"], env=launcher_environment, check=False
    )
    assert result.returncode == 42
    assert not (Path(launcher_environment["FIAB_ROOT"]) / "firstrun").exists()


def test_failed_initial_install_retries_default_plugins(
    launcher_environment: dict[str, str],
) -> None:
    root = Path(launcher_environment["FIAB_ROOT"])
    (root / "firstrun").touch()
    python = Path(launcher_environment["MOCK_PYTHON"])
    executable(python, """printf 'first=%s\\n' "$FIAB_FIRSTRUN" >> "$CALLS"\n""")
    subprocess.run(["bash", str(LAUNCHER), "run"], env=launcher_environment, check=True)
    assert "first=true" in Path(launcher_environment["CALLS"]).read_text()
