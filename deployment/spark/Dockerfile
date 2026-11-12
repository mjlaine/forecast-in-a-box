# syntax=docker/dockerfile:1
ARG NVIDIA_IMAGE=nvcr.io/nvidia/pytorch:26.05-py3
FROM ${NVIDIA_IMAGE}

USER root
RUN apt-get update \
    && apt-get install -y --no-install-recommends bash curl ca-certificates \
        libgfortran5 libgomp1 gdal-bin libgdal-dev g++ libglib2.0-0t64 \
        libudunits2-dev tini \
    && rm -rf /var/lib/apt/lists/*

ENV UDUNITS2_XML_PATH=/usr/share/xml/udunits/udunits2.xml \
    FIAB_ROOT=/var/lib/fiab \
    FIAB_SPARK_HOME=/opt/fiab/spark \
    FIAB_PYTHON=/opt/fiab/python \
    FIAB_REAL_UV=/opt/fiab/uv-real
WORKDIR /opt/fiab

RUN --mount=type=cache,target=/root/.cache/pip \
    test -f /etc/pip/constraint.txt \
    && python -c 'import torch, flash_attn; print(torch.__version__, flash_attn.__version__)' \
    && python -m pip install --constraint /etc/pip/constraint.txt uv \
    && python -m pip install --constraint /etc/pip/constraint.txt --ignore-installed --no-deps \
        PyYAML Pygments pytest 'iniconfig>=1.0.1' 'pluggy>=1.5,<2' \
    && ln -s "$(command -v uv)" /opt/fiab/uv-real \
    && python -c 'import sys; from pathlib import Path; Path("/opt/fiab/python").symlink_to(sys.executable)'

COPY scripts/fiab.sh scripts/fiab-spark.sh /opt/fiab/
COPY deployment/spark/prepare.py deployment/spark/prepare_catalog.py \
    deployment/spark/worker_install.py deployment/spark/check_gpu.py /opt/fiab/spark/
COPY deployment/spark/bin/uv /opt/fiab/spark/bin/uv
RUN chmod 755 /opt/fiab/fiab*.sh /opt/fiab/spark/prepare.py /opt/fiab/spark/bin/uv \
    && python /opt/fiab/spark/worker_install.py --snapshot /opt/fiab/spark/gpu-constraints.txt \
    && cat /etc/pip/constraint.txt /opt/fiab/spark/gpu-constraints.txt > /opt/fiab/spark/constraints.txt

WORKDIR /var/lib/fiab
EXPOSE 8000
ENTRYPOINT ["/usr/bin/tini", "-g", "--", "/opt/fiab/fiab-spark.sh"]
CMD ["run"]
