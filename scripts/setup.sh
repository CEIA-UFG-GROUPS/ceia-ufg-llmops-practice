#!/usr/bin/env bash
# Pre-class setup (`make setup`). Idempotent and never needs sudo: run it again any time.
#
#   1. .env from .env.example (only if missing)
#   2. Python env (uv sync)
#   3. DVC data from the public remote (dvc pull -r public)
#   4. Docker images (pull pinned images, build the app image)
#   5. BGE-M3 into the Hugging Face cache shared with the containers
#
# Env: HF_CACHE_DIR (default $HF_HOME or ~/.cache/huggingface), SKIP_DOCKER=1, SKIP_MODEL=1.
set -eu

cd "$(dirname "$0")/.."

step() { printf '\n==> %s\n' "$1"; }
warn() { printf 'AVISO: %s\n' "$1" >&2; }
have() { command -v "$1" >/dev/null 2>&1; }

if ! have uv; then
  echo "ERRO: uv não encontrado. Instale sem sudo:" >&2
  echo "  curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
  exit 1
fi

HF_CACHE_DIR="${HF_CACHE_DIR:-${HF_HOME:-$HOME/.cache/huggingface}}"
export HF_CACHE_DIR
APP_UID="$(id -u)"
APP_GID="$(id -g)"
export APP_UID APP_GID

# ------------------------------------------------------------------ 1. .env
step "Arquivo .env"
if [ -f .env ]; then
  echo ".env já existe (mantido)."
else
  cp .env.example .env
  echo "Criado .env a partir de .env.example (LLM_PROVIDER=vllm, para máquina com GPU)."
  echo "Sem GPU: troque LLM_PROVIDER para openai ou gemini e preencha a chave da API."
fi
# Created here (not by Docker) so the bind mounts belong to you, not to root.
mkdir -p runtime/logs "$HF_CACHE_DIR"

# ------------------------------------------------------------------ 2. Python
step "Ambiente Python (uv sync)"
uv sync

# ------------------------------------------------------------------ 3. DVC
step "Dados versionados (dvc pull -r public)"
public_url="$(uv run dvc remote list | awk '$1 == "public" { print $2 }')"
case "$public_url" in
  *CHANGE_ME*)
    warn "o remote DVC 'public' ainda aponta para o placeholder ($public_url)."
    warn "Os mantenedores precisam publicar os dados (scripts/publish_dvc_store.sh) e"
    warn "trocar CHANGE_ME em .dvc/config. Pulando o dvc pull."
    ;;
  "")
    warn "remote DVC 'public' não configurado em .dvc/config. Pulando o dvc pull."
    ;;
  *)
    if ! uv run dvc pull -r public; then
      warn "dvc pull falhou (rede ou remote fora do ar). Rode de novo: uv run dvc pull -r public"
    fi
    ;;
esac

# ------------------------------------------------------------------ 4. Docker
step "Imagens Docker"
if [ "${SKIP_DOCKER:-0}" = "1" ]; then
  echo "SKIP_DOCKER=1: pulando."
elif ! have docker || ! docker version >/dev/null 2>&1; then
  warn "Docker indisponível para o seu usuário (sem sudo). Rode 'make doctor' para a dica."
else
  compose_files="-f compose.yaml"
  if have nvidia-smi && nvidia-smi -L >/dev/null 2>&1; then
    echo "GPU NVIDIA detectada: baixando também o vLLM (compose.gpu.yaml, ~11 GB)."
    compose_files="$compose_files -f compose.gpu.yaml"
  fi
  # shellcheck disable=SC2086 # word splitting of the -f list is intended
  docker compose $compose_files --profile bootstrap pull --ignore-buildable
  # shellcheck disable=SC2086
  docker compose $compose_files --profile bootstrap build
fi

# ------------------------------------------------------------------ 5. BGE-M3
step "Modelo de embeddings BAAI/bge-m3 em $HF_CACHE_DIR"
if [ "${SKIP_MODEL:-0}" = "1" ]; then
  echo "SKIP_MODEL=1: pulando."
else
  # Loading through sentence-transformers downloads exactly the files the RAG uses.
  HF_HOME="$HF_CACHE_DIR" uv run python -c \
    "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-m3', device='cpu'); print('BGE-M3 pronto no cache.')"
fi

step "Pronto. Agora rode: make doctor"
