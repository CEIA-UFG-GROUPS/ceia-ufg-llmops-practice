.PHONY: setup doctor up up-gpu down reset ps urls test lint 	etapa-00 etapa-01 etapa-02 etapa-03 etapa-04 etapa-05 etapa-06 etapa-07 etapa-08 etapa-09 etapa-10 etapa-11

PREFECT_UI := http://localhost:4200
MLFLOW_UI := http://localhost:5000

COMPOSE := docker compose -f compose.yaml
COMPOSE_GPU := docker compose -f compose.yaml -f compose.gpu.yaml
INFRA := qdrant mlflow prefect minio

# The app image runs as your uid/gid so bind mounts (runtime/, HF cache) stay writable,
# and the containers share the host Hugging Face cache (BGE-M3 from `make setup`).
export APP_UID ?= $(shell id -u 2>/dev/null || echo 1000)
export APP_GID ?= $(shell id -g 2>/dev/null || echo 1000)
export HF_CACHE_DIR ?= $(or $(HF_HOME),$(HOME)/.cache/huggingface)

# Antes da aula: .env, uv sync, dvc pull -r public, imagens Docker e BGE-M3 (idempotente).
setup:
	bash scripts/setup.sh

# Checagem do ambiente (Docker sem sudo, portas, .env, chave, GPU, dados, disco).
doctor:
	uv run python scripts/doctor.py

# Sobe a stack sem GPU: infra -> bucket do DVC + bootstrap (indexa o corpus v1 e
# registra classificador/prompts no MLflow) -> RAG v1/v2, gateway e Open WebUI.
up:
	@mkdir -p runtime/logs "$(HF_CACHE_DIR)"
	$(COMPOSE) up -d --wait $(INFRA)
	$(COMPOSE) --profile bootstrap run --rm minio-init
	$(COMPOSE) --profile bootstrap run --rm bootstrap
	$(COMPOSE) up -d --wait
	@$(MAKE) --no-print-directory urls

# Mesma coisa com vLLM e embeddings em CUDA (máquina com GPU NVIDIA).
up-gpu:
	@mkdir -p runtime/logs "$(HF_CACHE_DIR)"
	$(COMPOSE_GPU) up -d --wait $(INFRA)
	$(COMPOSE_GPU) --profile bootstrap run --rm minio-init
	$(COMPOSE_GPU) --profile bootstrap run --rm bootstrap
	$(COMPOSE_GPU) up -d --wait
	@$(MAKE) --no-print-directory urls
	@echo "vLLM (API OpenAI):  http://localhost:8001/v1"

# Para a stack (com ou sem GPU); os volumes (índice, MLflow, Prefect...) ficam.
down:
	$(COMPOSE_GPU) --profile bootstrap down --remove-orphans

# Para a stack e apaga TODOS os volumes nomeados e o log do gateway (o cache do HF fica).
reset:
	$(COMPOSE_GPU) --profile bootstrap down --volumes --remove-orphans
	rm -rf runtime/logs

ps:
	$(COMPOSE_GPU) ps

urls:
	@echo ""
	@echo "Gateway (RAG):      http://localhost:8000/docs"
	@echo "RAG v1 / v2:        http://localhost:8101/docs  http://localhost:8102/docs"
	@echo "Open WebUI:         http://localhost:3000"
	@echo "MCP (streamable):   http://localhost:8765/mcp"
	@echo "MLflow:             $(MLFLOW_UI)"
	@echo "Prefect:            $(PREFECT_UI)"
	@echo "Qdrant:             http://localhost:6333/dashboard"
	@echo "MinIO (console):    http://localhost:9001  (minioadmin / minioadmin)"

test:
	uv run pytest -m "not integration"

lint:
	uv run ruff check .

# Etapa 00: visão geral -- checagem do ambiente, estado dos serviços e URLs.
etapa-00:
	-uv run python scripts/doctor.py
	@echo ""
	$(COMPOSE_GPU) ps --format "table {{.Service}}	{{.Status}}	{{.Ports}}"
	@$(MAKE) --no-print-directory urls

# Etapa 01: dados versionados com DVC + validação com Great Expectations/Pytest
etapa-01:
	uv run dvc pull
	uv run pytest tests/validation -v
	uv run python scripts/etapa_01.py

# Etapa 02: features por chunk no Feast (apply + materialize) e reranking
etapa-02:
	uv run python scripts/etapa_02.py

# Etapas 03-06 assumem a stack de serviços no ar (`make up`: Prefect, MLflow e Qdrant
# do compose.yaml). Os flows usam QDRANT_URL/MLFLOW_TRACKING_URI do .env e reportam ao
# servidor Prefect abaixo. Sem Docker, rode o CLI direto com `--qdrant memory` e
# `--mlflow-uri sqlite:///runtime/mlflow.db` (o Prefect sobe um servidor temporário).
etapa-03 etapa-04: export PREFECT_API_URL ?= $(PREFECT_UI)/api

# Etapa 03: pipelines de indexação e treino orquestrados com Prefect
etapa-03:
	uv run python -m llmops_recap.pipelines.flows index
	uv run python -m llmops_recap.pipelines.flows train
	@echo "Flow runs na UI do Prefect: $(PREFECT_UI)"
	@echo "Runs e modelo registrado no MLflow: $(MLFLOW_UI)"

# Etapa 04: avaliação das variantes v1 e v2 do RAG, rastreada no MLflow
etapa-04:
	uv run python -m llmops_recap.pipelines.flows evaluate --variant v1
	uv run python -m llmops_recap.pipelines.flows evaluate --variant v2
	@echo "Compare v1 x v2 no MLflow: $(MLFLOW_UI) > Experiments > rag-eval"
	@echo "(selecione os runs eval-v1 e eval-v2 e clique em Compare)"

# Etapa 05: Model Registry (alias champion) e Prompt Registry (versões/aliases dos prompts)
etapa-05:
	uv run python scripts/etapa_05.py
	@echo "Registry no MLflow: $(MLFLOW_UI) > Models e > Prompts"

# Etapa 06: explicabilidade (SHAP) e fairness do classificador de tópico
etapa-06:
	uv run python -m llmops_recap.classifier.train --shap-png reports/shap_summary.png

# Etapa 07: servindo modelos pesados com vLLM (nvidia-smi, /v1/models, tool calling).
# Requer `make up-gpu`; sem GPU, imprime o aviso para assistir no monitor.
etapa-07:
	uv run python scripts/etapa_07.py

# Etapa 08: estratégias de deploy (canary, blue-green, shadow) via gateway.
# Assume a stack no ar (`make up`): gateway em :8000 na frente de rag-v1 e rag-v2.
etapa-08:
	uv run python scripts/etapa_08.py

# Etapa 09: tráfego sintético (referência x fora do corpus) e relatório de drift (Evidently).
# Assume a stack no ar (`make up`): gateway em :8000 gravando o log em runtime/logs/.
etapa-09:
	uv run python scripts/etapa_09.py

# Etapa 10: CI/CD para ML -- fluxo fork -> PR -> GitHub Actions -> comentário do CML.
# Gera localmente o relatório do CML (reports/metrics_v*.json x baseline; ver etapa-04).
etapa-10:
	uv run python scripts/etapa_10.py

# Etapa 11: grand finale -- servidor MCP (tools sobre RAG, MLflow e gateway) + Open WebUI.
# Assume a stack no ar (`make up`): serviço mcp em :8765/mcp e Open WebUI em :3000.
etapa-11:
	uv run python scripts/etapa_11.py
