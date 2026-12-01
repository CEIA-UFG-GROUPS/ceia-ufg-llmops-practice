"""HTTP service for one RAG variant.

  POST /ask {"question": "..."} -> RagAnswer
  GET  /health                  -> {"status", "variant", "provider", "model"}

The embedding model is warmed up in the lifespan, before the server accepts requests, so
`/health` (the compose healthcheck) only answers once retrieval is ready.

LLM failures (missing/invalid key, quota, unreachable vLLM) return 503 with a
PT-BR message that names the provider and suggests switching `LLM_PROVIDER`.

Run (variant from RAG_VARIANT, port from PORT, default 8101):
  python -m llmops_recap.rag.service
"""

import logging
import os
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, StringConstraints
from qdrant_client import QdrantClient

from llmops_recap.config import Settings
from llmops_recap.index.embeddings import BgeM3Embedder, Embedder, warm_up
from llmops_recap.llm import LLMError
from llmops_recap.rag.pipeline import RagAnswer, RagPipeline
from llmops_recap.tracking.registry import check_server, load_champion_classifier

logger = logging.getLogger(__name__)

DEFAULT_PORT = 8101


class AskRequest(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


def create_app(pipeline: RagPipeline) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Load BGE-M3 before the port answers (lazy otherwise: the first /ask would pay it).
        warm_up(pipeline.embedder)
        yield

    app = FastAPI(title=f"RAG {pipeline.variant}", lifespan=lifespan)

    @app.exception_handler(LLMError)
    async def llm_error_handler(request: Request, exc: LLMError) -> JSONResponse:
        logger.warning("LLM error: %s", exc)
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    # Sync handler: FastAPI runs it in a worker thread (embedding + LLM call block).
    @app.post("/ask", response_model=RagAnswer)
    def ask(body: AskRequest) -> RagAnswer:
        return pipeline.answer(body.question)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {
            "status": "ok",
            "variant": pipeline.variant,
            "provider": pipeline.provider,
            "model": pipeline.model,
        }

    return app


def _load_classifier(settings: Settings):
    """Champion topic classifier, or None (no topic filter) if the Registry can't serve it."""
    try:
        # Fail fast on a down HTTP server instead of MLflow's minutes of retries.
        check_server(settings.mlflow_tracking_uri)
        return load_champion_classifier(settings=settings)
    except Exception as exc:  # noqa: BLE001 - any Registry failure -> run without filter
        logger.warning(
            "Topic classifier unavailable from MLflow (%s); answering without topic filter", exc
        )
        return None


def build_pipeline_from_settings(
    settings: Settings,
    *,
    embedder: Embedder | None = None,
    qdrant: QdrantClient | None = None,
    feature_repo: str | None = "feature_repo",
) -> RagPipeline:
    """Wire the production pipeline: BGE-M3, Qdrant server, MLflow champion and prompt."""
    return RagPipeline(
        settings,
        embedder=embedder or BgeM3Embedder(settings),
        qdrant=qdrant or QdrantClient(url=settings.qdrant_url),
        classifier=_load_classifier(settings),
        feature_repo=feature_repo,
    )


def main() -> None:
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    settings = Settings()
    app = create_app(build_pipeline_from_settings(settings))
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", DEFAULT_PORT))
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
