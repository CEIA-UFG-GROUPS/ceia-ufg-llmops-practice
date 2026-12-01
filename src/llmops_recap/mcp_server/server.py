"""MCP server exposing the RAG assistant, MLflow and the deploy gateway as tools.

Transport: streamable HTTP on `0.0.0.0:8765`, endpoint `/mcp` (plus `GET /health`).
Tools (the docstrings below are what the LLM reads):

  ask                 question -> answer of the RAG, through the gateway (`POST /ask`)
  search_docs         semantic search in Qdrant (BGE-M3 embeddings, no LLM call)
  list_runs           latest MLflow runs of an experiment (default `rag-eval`)
  get_model_version   registered model version behind an alias (default champion)
  get_gateway_config  current routing of the gateway (`GET /admin/config`)
  set_gateway_config  partial routing update, validated before `PUT /admin/config`

Every failure (gateway down or answering an error, invalid config, MLflow down, unknown
model/alias, Qdrant error) becomes a tool error with a clear message for the LLM; the
server never lets an exception escape a tool.

Configuration: GATEWAY_URL (default http://localhost:8000), plus the usual Settings
(QDRANT_URL, QDRANT_COLLECTION, MLFLOW_TRACKING_URI, EMBEDDING_*). HOST/PORT override the
bind address. The embedder is loaded (and warmed up) before the port opens, so the
compose healthcheck only turns green once `search_docs` is ready.

Run:
  python -m llmops_recap.mcp_server.server
"""

import logging
import os
import re
import threading
import time
from datetime import UTC, datetime
from typing import Annotated, Any

import httpx
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from pydantic import Field, ValidationError
from qdrant_client import QdrantClient
from starlette.requests import Request
from starlette.responses import JSONResponse

from llmops_recap.config import Settings
from llmops_recap.gateway.routing import GatewayConfig
from llmops_recap.index.embeddings import Embedder
from llmops_recap.index.store import search
from llmops_recap.topics import TOPICS
from llmops_recap.tracking.registry import CHAMPION_ALIAS, CLASSIFIER_NAME, check_server

logger = logging.getLogger(__name__)

SERVER_NAME = "llmops-recap"
DEFAULT_GATEWAY_URL = "http://localhost:8000"
DEFAULT_PORT = 8765
MCP_PATH = "/mcp"
# `ask` waits for the LLM behind the gateway (whose own upstream timeout is 120 s).
ASK_TIMEOUT_S = 150.0
ADMIN_TIMEOUT_S = 10.0
EVAL_EXPERIMENT = "rag-eval"

INSTRUCTIONS = (
    "Tools for an LLMOps class: a RAG assistant over MLOps tool docs (DVC, MLflow, "
    "Prefect, Feast, Evidently, vLLM, Kubernetes, MCP...), its MLflow experiments and "
    "model registry, and the deploy gateway that routes traffic between RAG variants v1 "
    "and v2 (canary, blue_green, shadow)."
)

# Per-topic breakdowns (`accuracy_dvc`, ...) are left out of run summaries.
_TOPIC_METRIC = re.compile(
    r"^accuracy_(" + "|".join(re.escape(t.replace("-", "_")) for t in TOPICS) + r")$"
)


class Backends:
    """External dependencies of the tools, injectable for tests.

    - gateway: one short-lived `httpx.AsyncClient` per call on `gateway_url`
      (`gateway_transport` replaces the network, e.g. `httpx.MockTransport`).
    - embedder / qdrant: built on first use (BGE-M3 is heavy), or injected.
    - MLflow: `MlflowClient` on `settings.mlflow_tracking_uri`, after a fast health check.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        gateway_url: str | None = None,
        gateway_transport: httpx.AsyncBaseTransport | None = None,
        embedder: Embedder | None = None,
        qdrant: QdrantClient | None = None,
    ) -> None:
        self.settings = settings or Settings()
        self.gateway_url = (
            gateway_url or os.environ.get("GATEWAY_URL") or DEFAULT_GATEWAY_URL
        ).rstrip("/")
        self.gateway_transport = gateway_transport
        self._embedder = embedder
        self._qdrant = qdrant
        self._lock = threading.Lock()

    # ------------------------------------------------------------ gateway
    def gateway_client(self, timeout: float) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self.gateway_url, transport=self.gateway_transport, timeout=timeout
        )

    async def gateway_request(
        self, method: str, path: str, *, json: Any = None, timeout: float = ADMIN_TIMEOUT_S
    ) -> httpx.Response:
        """Call the gateway; transport failures and HTTP errors become `ToolError`."""
        url = f"{self.gateway_url}{path}"
        try:
            async with self.gateway_client(timeout) as client:
                resp = await client.request(method, path, json=json)
        except httpx.TimeoutException as exc:
            raise ToolError(
                f"The gateway did not answer {method} {url} in {timeout:.0f} s."
            ) from exc
        except httpx.HTTPError as exc:
            raise ToolError(
                f"The gateway is unreachable at {self.gateway_url} ({type(exc).__name__}). "
                "Is the stack up (`make up`)?"
            ) from exc
        if resp.status_code >= 400:
            raise ToolError(
                f"The gateway answered HTTP {resp.status_code} to {method} {path}: "
                f"{_error_detail(resp)}"
            )
        return resp

    # ------------------------------------------------------------ retrieval
    def embedder(self) -> Embedder:
        with self._lock:
            if self._embedder is None:
                from llmops_recap.index.embeddings import BgeM3Embedder

                self._embedder = BgeM3Embedder(self.settings)
            return self._embedder

    def qdrant(self) -> QdrantClient:
        with self._lock:
            if self._qdrant is None:
                self._qdrant = QdrantClient(url=self.settings.qdrant_url)
            return self._qdrant

    def warm_up(self) -> None:
        """Load the embedding model now (first `encode`) instead of on the first search."""
        started = time.perf_counter()
        self.embedder().encode(["warmup"])
        logger.info("Embedder warmed up in %.1f s", time.perf_counter() - started)

    # ------------------------------------------------------------ MLflow
    def mlflow(self):
        from mlflow import MlflowClient

        uri = self.settings.mlflow_tracking_uri
        try:
            # Fail fast: the MLflow HTTP client retries with backoff for minutes.
            check_server(uri)
        except Exception as exc:  # noqa: BLE001 - any failure means "server down"
            raise ToolError(
                f"MLflow tracking server unreachable at {uri} ({type(exc).__name__}). "
                "Is the stack up (`make up`)?"
            ) from exc
        return MlflowClient(tracking_uri=uri, registry_uri=uri)


def _error_detail(resp: httpx.Response) -> str:
    """Readable error detail of a gateway response (FastAPI `detail`, 422 lists included)."""
    try:
        detail = resp.json().get("detail", resp.text)
    except (ValueError, AttributeError):
        detail = resp.text
    if isinstance(detail, list):
        return "; ".join(_format_error(err) for err in detail if isinstance(err, dict)) or str(
            detail
        )
    return str(detail) or f"HTTP {resp.status_code}"


def _format_error(err: dict[str, Any]) -> str:
    loc = ".".join(str(p) for p in err.get("loc", ()) if p != "body")
    return f"{loc}: {err.get('msg')}" if loc else str(err.get("msg"))


def _iso(ms: int | None) -> str | None:
    return None if ms is None else datetime.fromtimestamp(ms / 1000, UTC).isoformat()


def _main_metrics(metrics: dict[str, float]) -> dict[str, float]:
    return {
        key: round(value, 4)
        for key, value in sorted(metrics.items())
        if not _TOPIC_METRIC.match(key)
    }


def create_server(backends: Backends | None = None) -> FastMCP:
    """FastMCP server with the six tools wired to `backends`."""
    deps = backends or Backends()
    mcp = FastMCP(SERVER_NAME, instructions=INSTRUCTIONS)

    @mcp.custom_route("/health", methods=["GET"])
    async def health(request: Request) -> JSONResponse:
        return JSONResponse({"status": "ok", "gateway_url": deps.gateway_url})

    @mcp.tool
    async def ask(
        question: Annotated[str, Field(description="Question about MLOps/LLMOps tools.")],
    ) -> dict[str, Any]:
        """Ask the RAG assistant (MLOps tool docs) a question, through the deploy gateway.

        Returns the answer text, the RAG variant that answered (`variant`: v1 or v2, chosen
        by the gateway's current routing), the predicted topic and the numbered sources the
        answer cites as [n]. Costs one LLM call; can take tens of seconds.
        """
        if not question.strip():
            raise ToolError("The question is empty.")
        resp = await deps.gateway_request(
            "POST", "/ask", json={"question": question}, timeout=ASK_TIMEOUT_S
        )
        try:
            body = resp.json()
        except ValueError as exc:
            raise ToolError("The gateway answered with invalid JSON.") from exc
        return {
            "variant": resp.headers.get("X-Variant") or body.get("variant"),
            "answer": body.get("answer"),
            "topic": body.get("topic"),
            "topic_proba": body.get("topic_proba"),
            "sources": [
                {
                    "n": i,
                    "source": hit.get("source"),
                    "topic": hit.get("topic"),
                    "score": hit.get("score"),
                }
                for i, hit in enumerate(body.get("hits") or [], 1)
            ],
            "provider": body.get("provider"),
            "model": body.get("model"),
            "latency_ms": body.get("latency_ms"),
        }

    @mcp.tool
    def search_docs(
        query: Annotated[str, Field(description="Text to search for in the docs.")],
        k: Annotated[int, Field(ge=1, le=20, description="Number of chunks to return.")] = 5,
        topic: Annotated[
            str | None,
            Field(description="Restrict to one topic slug: " + ", ".join(TOPICS) + "."),
        ] = None,
    ) -> list[dict[str, Any]]:
        """Semantic search over the indexed MLOps docs (no LLM call, no answer generation).

        Returns the top-k chunks by cosine similarity, each with `text`, `source` (file),
        `topic` and `score` (higher is more similar). Use it to inspect what the RAG can
        retrieve, optionally restricted to one topic.
        """
        if not query.strip():
            raise ToolError("The query is empty.")
        if topic is not None and topic not in TOPICS:
            raise ToolError(f"Unknown topic '{topic}'. Valid topics: {', '.join(TOPICS)}.")
        settings = deps.settings
        try:
            hits = search(
                query,
                embedder=deps.embedder(),
                client=deps.qdrant(),
                collection=settings.qdrant_collection,
                k=k,
                topic=topic,
            )
        except Exception as exc:  # noqa: BLE001 - Qdrant down, missing collection, model...
            raise ToolError(
                f"Search failed on Qdrant {settings.qdrant_url} collection "
                f"'{settings.qdrant_collection}': {type(exc).__name__}: {exc}"
            ) from exc
        return [
            {
                "chunk_id": h.chunk_id,
                "source": h.source,
                "topic": h.topic,
                "score": round(h.score, 4),
                "text": h.text,
            }
            for h in hits
        ]

    @mcp.tool
    def list_runs(
        experiment: Annotated[
            str, Field(description="MLflow experiment name, e.g. rag-eval or topic-classifier.")
        ] = EVAL_EXPERIMENT,
        max_results: Annotated[int, Field(ge=1, le=50, description="How many runs.")] = 5,
    ) -> list[dict[str, Any]]:
        """List the most recent MLflow runs of an experiment, newest first.

        Each run has `run_id`, `run_name`, `status`, `start_time`, its `params` and its main
        `metrics` (rag-eval: hit_at_k, refusal_accuracy, faithfulness, relevance;
        topic-classifier: accuracy, fairness_gap...). Use it to compare RAG variants v1/v2.
        """
        client = deps.mlflow()
        try:
            exp = client.get_experiment_by_name(experiment)
            if exp is None:
                names = sorted(e.name for e in client.search_experiments())
                raise ToolError(
                    f"MLflow experiment '{experiment}' not found. Existing experiments: "
                    f"{', '.join(names) or 'none'}."
                )
            runs = client.search_runs(
                [exp.experiment_id],
                order_by=["attributes.start_time DESC"],
                max_results=max_results,
            )
        except ToolError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise ToolError(f"MLflow query failed: {type(exc).__name__}: {exc}") from exc
        return [
            {
                "run_id": run.info.run_id,
                "run_name": run.info.run_name,
                "status": run.info.status,
                "start_time": _iso(run.info.start_time),
                "params": dict(sorted(run.data.params.items())),
                "metrics": _main_metrics(run.data.metrics),
            }
            for run in runs
        ]

    @mcp.tool
    def get_model_version(
        name: Annotated[str, Field(description="Registered model name.")] = CLASSIFIER_NAME,
        alias: Annotated[str, Field(description="Alias, e.g. champion.")] = CHAMPION_ALIAS,
    ) -> dict[str, Any]:
        """Get the MLflow Model Registry version that an alias points to.

        Defaults to the topic classifier's `champion` (the version serving in the RAG).
        Returns `version`, `run_id`, all `aliases` of that version, its creation time,
        tags and the main metrics of the training run (e.g. accuracy, fairness_gap).
        """
        client = deps.mlflow()
        try:
            mv = client.get_model_version_by_alias(name, alias)
        except Exception as exc:  # noqa: BLE001 - unknown model or alias
            raise ToolError(
                f"No version of model '{name}' with alias '{alias}' in the MLflow registry "
                f"({type(exc).__name__}: {exc})."
            ) from exc
        metrics: dict[str, float] = {}
        if mv.run_id:
            try:
                metrics = _main_metrics(client.get_run(mv.run_id).data.metrics)
            except Exception as exc:  # noqa: BLE001 - metrics are a nice-to-have
                logger.warning("Run %s of %s v%s unavailable: %s", mv.run_id, name, mv.version, exc)
        return {
            "name": mv.name,
            "alias": alias,
            "version": str(mv.version),
            "aliases": list(mv.aliases or []),
            "run_id": mv.run_id,
            "status": mv.status,
            "created_at": _iso(mv.creation_timestamp),
            "description": mv.description or "",
            "tags": dict(mv.tags or {}),
            "metrics": metrics,
        }

    @mcp.tool
    async def get_gateway_config() -> dict[str, Any]:
        """Get the deploy gateway's current routing between RAG variants v1 and v2.

        Returns `mode` (canary: `canary_weight`% of requests go to v2, the rest to v1;
        blue_green: all traffic goes to `active`; shadow: `active` answers and the other
        variant receives a copy that is only logged), `canary_weight` (0-100) and `active`.
        """
        resp = await deps.gateway_request("GET", "/admin/config")
        return resp.json()

    @mcp.tool
    async def set_gateway_config(
        mode: Annotated[
            str | None, Field(description="canary, blue_green or shadow. Omit to keep.")
        ] = None,
        canary_weight: Annotated[
            int | None,
            Field(description="Percentage of traffic sent to v2 in canary mode (0-100)."),
        ] = None,
        active: Annotated[
            str | None,
            Field(description="Variant answering in blue_green/shadow mode: v1 or v2."),
        ] = None,
    ) -> dict[str, Any]:
        """Change the deploy gateway's routing; only the fields you pass are changed.

        Examples: canary with half the traffic on v2 -> mode="canary", canary_weight=50;
        blue-green switch to v2 -> mode="blue_green", active="v2"; shadow test of v2 ->
        mode="shadow", active="v1". Invalid values are rejected and the current config is
        kept. Returns the new full config.
        """
        update = {
            key: value
            for key, value in {
                "mode": mode,
                "canary_weight": canary_weight,
                "active": active,
            }.items()
            if value is not None
        }
        if not update:
            raise ToolError("Nothing to change: pass mode, canary_weight and/or active.")
        try:
            # Partial check (the other fields take their defaults); the gateway merges it
            # with the current config and validates again.
            GatewayConfig.model_validate(update)
        except ValidationError as exc:
            errors = "; ".join(_format_error(err) for err in exc.errors(include_url=False))
            raise ToolError(f"Invalid gateway config {update}: {errors}. Nothing changed.") from exc
        resp = await deps.gateway_request("PUT", "/admin/config", json=update)
        return resp.json()

    return mcp


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    backends = Backends()
    logger.info(
        "MCP server: gateway %s, Qdrant %s, MLflow %s",
        backends.gateway_url,
        backends.settings.qdrant_url,
        backends.settings.mlflow_tracking_uri,
    )
    # Before the port opens: the healthcheck goes green only with the model in memory.
    backends.warm_up()
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", DEFAULT_PORT))
    create_server(backends).run(
        transport="http", host=host, port=port, path=MCP_PATH, show_banner=False
    )


if __name__ == "__main__":
    main()
