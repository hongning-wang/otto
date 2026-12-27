#!/usr/bin/env bash

set -euo pipefail
if [[ $# -eq 0 ]]; then
    echo "usage: $0 <command> [args...]" >&2
    exit 1
fi

REPO_ROOT="$(git rev-parse --show-toplevel)"
ENV_HASH="$(cat "$REPO_ROOT/Dockerfile" "$REPO_ROOT/pyproject.toml" "$REPO_ROOT/uv.lock" | sha256sum | cut -c1-12)"

SCRATCH="$(readlink -f "${SCRATCH:-$HOME/orcd/scratch}")"
SIF="${SCRATCH}/containers/otto-env-${ENV_HASH}.sif"

# load sif onto orcd
if [[ ! -f "$SIF" ]]; then
    mkdir -p "${SCRATCH}/containers" "${SCRATCH}/.apptainer/cache"
    APPTAINER_CACHEDIR="${SCRATCH}/.apptainer/cache" \
    APPTAINER_TMPDIR="/tmp" \
    apptainer pull "$SIF" "docker://ghcr.io/hongning-wang/otto-env:${ENV_HASH}"
fi

# clean up the exit
CACHE="$(mktemp -d /tmp/otto.XXXXXX)"
trap 'rm -rf "$CACHE"' EXIT

apptainer exec --nv --cleanenv --no-home \
    --bind "${REPO_ROOT}:/workspace" \
    --bind "${SCRATCH}:/scratch" \
    --bind "${CACHE}:/cache" \
    --pwd /workspace \
    --env HOME=/cache \
    --env SCRATCH=/scratch \
    "$SIF" \
    "$@"
