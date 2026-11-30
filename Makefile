.PHONY: setup test lint etapa-01 etapa-02 etapa-03 etapa-04 etapa-05 etapa-06 etapa-08 etapa-09

PREFECT_UI := http://localhost:4200
MLFLOW_UI := http://localhost:5000

setup:
	uv sync

test:
	uv run pytest -m "not integration"

lint:
	uv run ruff check .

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

# Etapa 08: estratégias de deploy (canary, blue-green, shadow) via gateway.
# Assume a stack no ar (`make up`): gateway em :8000 na frente de rag-v1 e rag-v2.
etapa-08:
	uv run python scripts/etapa_08.py

# Etapa 09: tráfego sintético (referência x fora do corpus) e relatório de drift (Evidently).
# Assume a stack no ar (`make up`): gateway em :8000 gravando o log em runtime/logs/.
etapa-09:
	uv run python scripts/etapa_09.py
