FROM nvidia/cuda:12.8.1-devel-ubuntu24.04

# copy from https://github.com/NVIDIA/nvflow/blob/85e0710585d694dd73b02ddb19e7412946ef5a83/dockerfiles/Dockerfile.nvflow
ENV DEBIAN_FRONTEND=noninteractive \
    UV_INSTALL_DIR=/usr/local/bin \
    UV_CACHE_DIR=/opt/uv-cache \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_PYTHON_PREFERENCE=only-managed

RUN apt-get update && apt-get install -y --no-install-recommends \
        git curl ca-certificates build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.9.24 /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/opt/uv-cache \
    uv sync --frozen --no-dev --no-install-project
RUN echo "/workspace/src" > /app/.venv/lib/python3.12/site-packages/otto.pth
ENV PATH="/app/.venv/bin:${PATH}" PYTHONUNBUFFERED=1