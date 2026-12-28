FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.9.24 /uv /usr/local/bin/uv 
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project
RUN echo "/workspace/src" > /app/.venv/lib/python3.12/site-packages/otto.pth
ENV PATH="/app/.venv/bin:${PATH}" PYTHONUNBUFFERED=1