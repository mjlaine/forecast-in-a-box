#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export FIAB_SPARK_HOME="${FIAB_SPARK_HOME:-$SCRIPT_DIR/../deployment/spark}"

if [ "${1:-run}" == help ]; then
    echo "fiab-spark.sh: FIAB installer and launcher for the NVIDIA Spark container"
    echo "Additional command: check (exercise Torch and Flash Attention on the GPU)"
    exec bash "$SCRIPT_DIR/fiab.sh" help
fi

export FIAB_ROOT="${FIAB_ROOT:-/var/lib/fiab}"
export FIAB_PYTHON="${FIAB_PYTHON:-python}"
export FIAB_SYSTEM_SITE_PACKAGES=true
export FIAB_UPDATE_LAUNCHER=false
export FIAB_ENV_SETUP="$FIAB_SPARK_HOME/prepare.py"
export UV_PATH="$FIAB_SPARK_HOME/bin/uv"
export UV_PYTHON_PREFERENCE=only-system
export UV_CONSTRAINT="$FIAB_SPARK_HOME/constraints.txt"
export PIP_CONSTRAINT="$UV_CONSTRAINT"
export fiab__backend__launch_browser=false
export FIAB_LOGSTDOUT=yea

# Override the ECMWF store while retaining other configured stores.
export fiab__external__artifact_stores__ecmwf__method=file
fiab__external__artifact_stores__ecmwf__url=$("$FIAB_PYTHON" -c \
    'import os; from pathlib import Path; print((Path(os.environ["FIAB_ROOT"]) / "spark/artifacts.json").resolve().as_uri())')
export fiab__external__artifact_stores__ecmwf__url

if [ "${1:-run}" == run ] || [ "${1:-}" == service ] || [ "${1:-}" == check ]; then
    "$FIAB_PYTHON" "$FIAB_SPARK_HOME/check_gpu.py"
fi
if [ "${1:-}" == check ]; then
    exit 0
fi
exec bash "$SCRIPT_DIR/fiab.sh" "$@"
