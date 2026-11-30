.PHONY: setup test lint

setup:
	uv sync

test:
	uv run pytest -m "not integration"

lint:
	uv run ruff check .
