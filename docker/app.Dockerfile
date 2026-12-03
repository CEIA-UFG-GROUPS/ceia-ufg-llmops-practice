# Single image for every Python service of the practice: rag-v1/rag-v2
# (`python -m llmops_recap.rag.service`), the deploy gateway
# (`python -m llmops_recap.gateway.app`), the MCP server
# (`python -m llmops_recap.mcp_server.server`) and the one-shot bootstrap
# (`python -m llmops_recap.pipelines.flows ...`).
#
# Build args:
#   TORCH_VARIANT=cpu  (default) torch from the PyTorch CPU index: no CUDA wheels, much
#                      smaller image. Embeddings run on CPU (EMBEDDING_DEVICE=cpu).
#   TORCH_VARIANT=cuda torch exactly as locked (PyPI CUDA build); used by compose.gpu.yaml.
#   APP_UID/APP_GID    uid/gid of the non-root `app` user. `make up` passes the host's
#                      `id -u`/`id -g` so bind mounts (runtime/, HF cache) stay writable.
#
# The context is the repo root:  docker build -f docker/app.Dockerfile .
# No BuildKit-only features (RUN --mount etc.): also builds with the legacy builder
# (DOCKER_BUILDKIT=0), for machines without BuildKit/buildx.

ARG PYTHON_IMAGE=python:3.11.18-slim-bookworm

FROM ghcr.io/astral-sh/uv:0.13.10 AS uv

# ---------------------------------------------------------------- builder
FROM ${PYTHON_IMAGE} AS builder

COPY --from=uv /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PYTHON=/usr/local/bin/python3.11 \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    UV_NO_CACHE=1

ARG TORCH_VARIANT=cpu
WORKDIR /app

COPY pyproject.toml uv.lock ./

# Dependencies only (cached while the lock does not change). For the CPU variant the
# CUDA stack (torch from PyPI, nvidia-*, cuda-*, triton) is skipped and torch is
# installed at the locked version from the PyTorch CPU index instead.
RUN set -eu; \
    if [ "$TORCH_VARIANT" = "cpu" ]; then \
      excludes="$(python -c 'import tomllib; pkgs = tomllib.load(open("uv.lock", "rb"))["package"]; print(" ".join("--no-install-package " + p["name"] for p in pkgs if p["name"] in ("torch", "triton") or p["name"].startswith(("nvidia-", "cuda-"))))')"; \
      torch_version="$(python -c 'import tomllib; print(next(p["version"] for p in tomllib.load(open("uv.lock", "rb"))["package"] if p["name"] == "torch"))')"; \
      uv sync --frozen --no-dev --no-install-project $excludes; \
      uv pip install --python /app/.venv/bin/python --no-deps \
        --index-url https://download.pytorch.org/whl/cpu "torch==${torch_version}"; \
    elif [ "$TORCH_VARIANT" = "cuda" ]; then \
      uv sync --frozen --no-dev --no-install-project; \
    else \
      echo "TORCH_VARIANT must be cpu or cuda (got '$TORCH_VARIANT')" >&2; exit 1; \
    fi

# The project itself, non-editable and without touching the dependencies above.
COPY README.md ./
COPY src ./src
RUN uv pip install --python /app/.venv/bin/python --no-deps .

# ---------------------------------------------------------------- runtime
FROM ${PYTHON_IMAGE}

ARG APP_UID=1000
ARG APP_GID=1000
# Reuse the group if the gid already exists in the base image.
RUN set -eu; \
    if ! getent group "$APP_GID" >/dev/null; then groupadd --gid "$APP_GID" app; fi; \
    useradd --create-home --uid "$APP_UID" --gid "$APP_GID" --shell /bin/bash app

WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
COPY feature_repo ./feature_repo

# data/features is a named volume (Feast registry + SQLite online store): a fresh
# volume copies this directory's ownership, so the non-root user can write it.
# The other data/ subdirectories are bind-mounted read-only from the host (DVC).
RUN mkdir -p data/features runtime/logs reports /home/app/.cache/huggingface \
    && chown -R "$APP_UID:$APP_GID" /app/data /app/runtime /app/reports /app/feature_repo \
       /home/app/.cache

ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/home/app/.cache/huggingface \
    FEAST_USAGE=False \
    HOST=0.0.0.0

USER app

EXPOSE 8000 8101 8102 8765
CMD ["python", "-m", "llmops_recap.rag.service"]
