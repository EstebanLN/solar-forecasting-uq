# Frozen runtime for the solar_uq experiments.
#
# docker/requirements.lock.txt lists every Python package, all of them public releases. The two machines
# that ran the experiments installed the same list, and scripts/run_grid.py refuses to run with another.
#
# CUDA itself comes from the nvidia-* wheels, so the base image needs no CUDA. The
# host only needs an NVIDIA driver that supports CUDA 13 (>= 580) and the NVIDIA
# Container Toolkit.
#
# Build from the repository root:
#   docker build -f docker/Dockerfile -t solar-uq:2026.12 .
# Data, runs and logs are mounted at run time (see docker/compose.yaml).

# syntax=docker/dockerfile:1
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Ubuntu 24.04 ships Python 3.12.3, the same interpreter the experiments ran on.
# procps provides ps, to inspect a running grid from inside the container.
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
        python3.12 python3.12-venv ca-certificates git procps libgomp1 \
 && rm -rf /var/lib/apt/lists/*

RUN python3.12 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH

COPY docker/requirements.lock.txt /tmp/
RUN pip install --no-deps --extra-index-url https://download.pytorch.org/whl/cu130 \
        -r /tmp/requirements.lock.txt

# The package is installed editable so solar_uq.paths.PROJECT_ROOT resolves to
# /workspace, where data/, runs/, results/ and logs/ are mounted.
WORKDIR /workspace
COPY pyproject.toml README.md CITATION.cff ./
COPY src ./src
RUN pip install --no-deps --no-build-isolation -e .

COPY scripts ./scripts
COPY tests ./tests
COPY docker/smoke_test.py docker/requirements.lock.txt ./docker/

CMD ["python", "docker/smoke_test.py"]
