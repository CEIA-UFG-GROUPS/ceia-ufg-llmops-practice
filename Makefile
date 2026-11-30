.PHONY: setup test lint etapa-01 etapa-02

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
