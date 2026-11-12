# FIAB installer for NVIDIA DGX Spark

This image supplies the NVIDIA GPU stack and the system dependencies needed by
FIAB. `scripts/fiab-spark.sh` delegates FIAB installation, release selection,
plugin installation and upgrades to `scripts/fiab.sh`. It installs released
wheels, including the frontend, without building this checkout's application.
No Anemoi model version is preinstalled or selected by the image.

## Build and run

The host needs a working NVIDIA driver and Docker GPU access. Check
`nvidia-smi` on the host first. Use Docker Compose 2.30 or newer.

Place your ECMWF API credentials in `~/.ecmwfapirc` on the host before starting
Compose. The file is mounted read-only at `/root/.ecmwfapirc` for FIAB and its
local workers. Compose reports an error if the host file is missing. Credentials
are not copied into the image or the FIAB data directory.

From `deployment/spark`:

```bash
docker compose build
docker compose run --rm fiab check
docker compose up
```

Open http://localhost:8000. From another computer, forward that port:

```bash
ssh -L 8000:localhost:8000 YOUR_USER@SPARK_HOST
```

The first run installs the latest FIAB release and its default plugins. Later
runs keep the selected release. To select an initial release explicitly:

```bash
docker compose run --rm fiab warmup v7.0.0
docker compose up
```

If GitHub's API is unavailable, the installer discovers and validates releases
through GitHub's release web pages. If the tag API returns HTTP 403 or 429,
catalog preparation uses the installed FIAB release's catalog. It reports the
fallback in the logs. An explicit `FIAB_SPARK_CATALOG_URL` is always honored;
errors from that source are reported without substituting another catalog.

The application and its installation are stored in `~/.fiab-spark-installer`.
This is separate from the older Spark example's `~/.fiab-spark` installation.
Do not reuse a venv created by the older image or the standalone installer.
Configure export paths under `/var/lib/fiab` to persist exported forecasts.
Package caches use the `fiab-cache` named volume. `docker compose down`
preserves both the installation and the cache.

## Upgrades

Stop the application before changing its environment:

```bash
docker compose down
docker compose run --rm fiab upgrade
docker compose up
```

The normal installer's major-version upgrade restrictions still apply. Its
`reinstall` command deletes the installation directory, including configuration,
data and downloaded checkpoints. Back up the directory before using it.

The image retains its bundled `fiab.sh` during release changes. This keeps the
Spark environment options available when installing releases whose launchers
do not have those options. Rebuild the image to pick up launcher changes.
FIAB wheels and plugins continue to use the normal release mechanisms.

Set `NVIDIA_IMAGE` before building to change the base image. Use an ARM64 image
with working Torch and Flash Attention packages, and preferably pin its digest.
After changing the base image, use a fresh installation directory. A persistent
venv may contain dependencies installed against the previous image.

## Python and model environments

The Spark launcher sets these optional standard installer settings:

- `FIAB_PYTHON`: use the NVIDIA image's existing interpreter.
- `FIAB_SYSTEM_SITE_PACKAGES=true`: expose the image's Python packages.
- `FIAB_UPDATE_LAUNCHER=false`: retain the image's bundled launcher.
- `FIAB_ENV_SETUP`: refresh the Spark catalog after preparing the environment.

These settings do not change the standalone installer's defaults.

The image snapshots Torch, Flash Attention and Triton versions. Both installers
apply these pins alongside NVIDIA's `/etc/pip/constraint.txt`. Cascade workers
inherit the image packages through `--system-site-packages`; their installation
commands use pip through a small uv adapter. Pip reuses inherited distributions,
and its installation report is converted into Cascade's expected package lines.
The release pylock is translated into pip requirements with its exact versions,
platform markers and SHA256 hashes. Pip installs this complete lock without
resolving extra dependencies, retaining NVIDIA constraints. Other application
installs, dependency checks and uv commands use the real uv. Unsupported lock
source types fail explicitly.

Before FIAB launches or warms up, `prepare.py` fetches the catalog selected by
the installed `fiab-core` version, using the normal core-tag selection. It
preserves every checkpoint and its metadata while replacing Torch and Flash
Attention requirements, including wheel URLs, with bare package names. The GPU
constraints then select the NVIDIA packages. Other requirements, such as model
and graph library versions, remain specific to each checkpoint.

The generated catalog is written atomically to `$FIAB_ROOT/spark/artifacts.json`.
Environment settings select it for the ECMWF store; the user's configuration
file and other configured stores are retained. Startup requires network access
to refresh the catalog. To use an explicit catalog, pass a container environment
variable `FIAB_SPARK_CATALOG_URL` containing an HTTP(S) or `file://` URL. Additional
artifact stores need their own compatible checkpoint requirements.

`check` exercises Torch and `flash_attn_func` on the GPU. It does not install
FIAB. `run` also performs this check before installation and application startup;
`warmup` and `upgrade` can prepare environments without a GPU.

A resolvable dependency set does not establish checkpoint compatibility with
NVIDIA's Torch version. Run a short forecast for each model you use and inspect
the worker logs. The launcher does not remove non-GPU dependency conflicts or
change checkpoint implementations. In particular, old AILA catalogs that pin
`anemoi-plugins-ecmwf-inference[regrid]==0.3.0` conflict with Open Data inputs that
require that package at `>=0.7.0`.

## Validation

Run the deployment tests from the repository root in an environment containing
pytest and packaging:

```bash
uv run --no-project --with pytest --with packaging python -m pytest deployment/spark
bash -n scripts/fiab.sh scripts/fiab-spark.sh deployment/spark/bin/uv
```

The tests cover the default installer, existing-interpreter installation,
environment setup failure, launcher preservation, catalog adaptation and worker
installation reporting. GPU forecast validation requires a working Spark GPU.

Validation on NVIDIA GB10 with the 26.05 image included a released FIAB v7.0.0
installation, ECMWF plugin registration, application dependency checks, worker
package installation, and the Torch/Flash Attention GPU check. Dependency dry
runs with FIAB v7 passed for all 10 non-AILA catalog entries. AILA v2 failed with
the Open Data plugin conflict described above. Forecasts have not been validated.
