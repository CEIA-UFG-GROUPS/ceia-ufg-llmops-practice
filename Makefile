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
	@echo "📖 docs/etapas/00-visao-geral-setup.md"

# Etapa 01: dados versionados com DVC + validação com Great Expectations/Pytest
etapa-01:
	-uv run dvc pull
	uv run pytest tests/validation -v
	uv run python scripts/etapa_01.py
	@echo "📖 docs/etapas/01-dados-dvc-validacao.md"

# Etapa 02: features por chunk no Feast (apply + materialize) e reranking
etapa-02:
	uv run python scripts/etapa_02.py
	@echo "📖 docs/etapas/02-feature-store-feast.md"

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
	@echo "📖 docs/etapas/03-pipelines-prefect.md"

# Etapa 04: avaliação das variantes v1 e v2 do RAG, rastreada no MLflow
etapa-04:
	uv run python -m llmops_recap.pipelines.flows evaluate --variant v1
	uv run python -m llmops_recap.pipelines.flows evaluate --variant v2
	@echo "Compare v1 x v2 no MLflow: $(MLFLOW_UI) > Experiments > rag-eval"
	@echo "(selecione os runs eval-v1 e eval-v2 e clique em Compare)"
	@echo "📖 docs/etapas/04-tracking-avaliacao-mlflow.md"

# Etapa 05: Model Registry (alias champion) e Prompt Registry (versões/aliases dos prompts)
etapa-05:
	uv run python scripts/etapa_05.py
	@echo "Registry no MLflow: $(MLFLOW_UI) > Models e > Prompts"
	@echo "📖 docs/etapas/05-model-registry.md"

# Etapa 06: explicabilidade (SHAP) e fairness do classificador de tópico
etapa-06:
	uv run python -m llmops_recap.classifier.train --shap-png reports/shap_summary.png
	@echo "📖 docs/etapas/06-explicabilidade-fairness-shap.md"

# Etapa 07: servindo modelos pesados com vLLM (nvidia-smi, /v1/models, tool calling).
# Requer `make up-gpu`; sem GPU, imprime o aviso para assistir no monitor.
etapa-07:
	uv run python scripts/etapa_07.py
	@echo "📖 docs/etapas/07-serving-vllm.md"

# Etapa 08: estratégias de deploy (canary, blue-green, shadow) via gateway.
# Assume a stack no ar (`make up`): gateway em :8000 na frente de rag-v1 e rag-v2.
etapa-08:
	uv run python scripts/etapa_08.py
	@echo "📖 docs/etapas/08-estrategias-deploy-gateway.md"

# Etapa 09: tráfego sintético (referência x fora do corpus) e relatório de drift (Evidently).
# Assume a stack no ar (`make up`): gateway em :8000 gravando o log em runtime/logs/.
etapa-09:
	uv run python scripts/etapa_09.py
	@echo "📖 docs/etapas/09-monitoramento-drift-evidently.md"

# Etapa 10: CI/CD para ML -- fluxo fork -> PR -> GitHub Actions -> comentário do CML.
# Gera localmente o relatório do CML (reports/metrics_v*.json x baseline; ver etapa-04).
etapa-10:
	uv run python scripts/etapa_10.py
	@echo "📖 docs/etapas/10-cicd-github-actions-cml.md"

# Etapa 11: grand finale -- servidor MCP (tools sobre RAG, MLflow e gateway) + Open WebUI.
# Assume a stack no ar (`make up`): serviço mcp em :8765/mcp e Open WebUI em :3000.
etapa-11:
	uv run python scripts/etapa_11.py
	@echo "📖 docs/etapas/11-mcp-open-webui.md"

# ------------------------------------------------------------ bônus: Kubernetes (kind)
# Cluster kind `llmops-recap` com ingress-nginx; RAG v1/v2 atrás de um Ingress canary em
# http://localhost:8080. Requer kind v0.33.0 e kubectl; antes, `make setup` (imagem do
# app, data/index via DVC e BGE-M3 no cache do HF) e o .env com a chave. Ver k8s/README.md.
.PHONY: k8s-up k8s-canary k8s-demo k8s-down

KIND_CLUSTER := llmops-recap
K8S_NS := llmops-recap
APP_IMAGE := llmops-recap-app:0.1.0
INGRESS_NGINX_MANIFEST := https://raw.githubusercontent.com/kubernetes/ingress-nginx/controller-v1.15.1/deploy/static/provider/kind/deploy.yaml
KUBECTL := kubectl --context kind-$(KIND_CLUSTER)

k8s-up:
	@test -f .env || { echo "Falta o .env (cp .env.example .env) com a chave de API."; exit 1; }
	@test -f data/index/embeddings.parquet || { echo "Falta data/index/embeddings.parquet: rode make setup."; exit 1; }
	@docker image inspect $(APP_IMAGE) >/dev/null 2>&1 || { echo "Falta a imagem $(APP_IMAGE): rode make setup."; exit 1; }
	@mkdir -p runtime "$(HF_CACHE_DIR)"
	sed -e "s|__REPO_DIR__|$(CURDIR)|g" -e "s|__HF_CACHE_DIR__|$(HF_CACHE_DIR)|g" \
		k8s/kind-config.yaml > runtime/kind-config.yaml
	kind get clusters 2>/dev/null | grep -qx $(KIND_CLUSTER) || \
		kind create cluster --name $(KIND_CLUSTER) --config runtime/kind-config.yaml
	kind load docker-image $(APP_IMAGE) --name $(KIND_CLUSTER)
	$(KUBECTL) apply -f $(INGRESS_NGINX_MANIFEST)
	$(KUBECTL) -n ingress-nginx wait --for=condition=available \
		deployment/ingress-nginx-controller --timeout=300s
	$(KUBECTL) apply -f k8s/namespace.yaml
	$(KUBECTL) -n $(K8S_NS) create secret generic llm-keys --from-env-file=.env \
		--dry-run=client -o yaml | $(KUBECTL) apply -f -
	$(KUBECTL) apply -f k8s/qdrant.yaml
	$(KUBECTL) -n $(K8S_NS) rollout status deployment/qdrant --timeout=180s
	$(KUBECTL) -n $(K8S_NS) delete job index-v1 --ignore-not-found
	$(KUBECTL) apply -f k8s/index-v1.yaml
	$(KUBECTL) -n $(K8S_NS) wait --for=condition=complete job/index-v1 --timeout=300s
	$(KUBECTL) apply -f k8s/rag-v1.yaml -f k8s/rag-v2.yaml -f k8s/ingress-canary.yaml
	$(KUBECTL) -n $(K8S_NS) rollout status deployment/rag-v1 --timeout=900s
	$(KUBECTL) -n $(K8S_NS) rollout status deployment/rag-v2 --timeout=900s
	@echo ""
	@echo "RAG no cluster:  curl -X POST http://localhost:8080/ask -H 'Content-Type: application/json' -d '{\"question\": \"O que é DVC?\"}'"
	@echo "Canary:          make k8s-canary WEIGHT=30 && make k8s-demo"

# Muda o peso do canary (0-100% para rag-v2) sem redeploy: make k8s-canary WEIGHT=30
k8s-canary:
	@case "$(WEIGHT)" in ''|*[!0-9]*) echo "Uso: make k8s-canary WEIGHT=<0-100>"; exit 1;; esac
	@test "$(WEIGHT)" -le 100 || { echo "WEIGHT deve estar entre 0 e 100."; exit 1; }
	$(KUBECTL) -n $(K8S_NS) annotate ingress rag-canary --overwrite \
		nginx.ingress.kubernetes.io/canary-weight=$(WEIGHT)

# 50 perguntas em http://localhost:8080/ask e a distribuição das variantes (custa 50 chamadas ao LLM)
k8s-demo:
	uv run python scripts/k8s_demo.py

# Apaga o cluster inteiro (o cache do HF e os dados do host ficam).
k8s-down:
	kind delete cluster --name $(KIND_CLUSTER)
