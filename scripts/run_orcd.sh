#!/usr/bin/env bash

set -euo pipefail
if [[ $# -eq 0 ]]; then
    echo "usage: $0 <command> [args...]" >&2
    exit 1
fi

if ! command -v apptainer >/dev/null 2>&1; then
    set +u
    module load apptainer
    set -u
fi

REPO_ROOT="$(git rev-parse --show-toplevel)"
ENV_HASH="$(cat "$REPO_ROOT/Dockerfile" "$REPO_ROOT/pyproject.toml" "$REPO_ROOT/uv.lock" | sha256sum | cut -c1-12)"

SCRATCH="$(readlink -f "${SCRATCH:-$HOME/orcd/scratch}")"
SIF="${SCRATCH}/containers/otto-env-${ENV_HASH}.sif"

# load sif onto orcd
if [[ ! -f "$SIF" ]]; then
    mkdir -p "${SCRATCH}/containers" "${SCRATCH}/.apptainer/cache" "${SCRATCH}/.apptainer/tmp"
    APPTAINER_CACHEDIR="${SCRATCH}/.apptainer/cache" \
    APPTAINER_TMPDIR="${SCRATCH}/.apptainer/tmp" \
    APPTAINER_MKSQUASHFS_ARGS="-processors 4" \
    apptainer build "$SIF" "docker://ghcr.io/hongning-wang/otto-env:${ENV_HASH}"
fi

# clean up the exit
CACHE="$(mktemp -d /tmp/otto.XXXXXX)"
trap 'rm -rf "$CACHE"' EXIT

ENV_ARGS=(--env SCRATCH=/scratch)
if [[ -f "${REPO_ROOT}/.env" ]]; then
    ENV_ARGS+=(--env-file "${REPO_ROOT}/.env")
fi

apptainer exec --nv --cleanenv \
    --home "${CACHE}:/cache" \
    --bind "${REPO_ROOT}:/workspace" \
    --bind "${SCRATCH}:/scratch" \
    --pwd /workspace \
    "${ENV_ARGS[@]}" \
    "$SIF" \
    "$@"
