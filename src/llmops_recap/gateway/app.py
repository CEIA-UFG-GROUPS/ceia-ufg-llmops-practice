"""Deploy gateway in front of the RAG variants v1 and v2.

  POST /ask {"question"}       -> RagAnswer of the chosen variant (header `X-Variant`)
  GET  /admin/config           -> current GatewayConfig
  PUT  /admin/config {...}     -> partial update, merged with the current config and
                                  validated (invalid -> 422, config unchanged)
  GET  /v1/models              -> OpenAI-compatible model list (`mlops-rag`)
  POST /v1/chat/completions    -> OpenAI-compatible chat (JSON or SSE with `stream: true`)
  GET  /health                 -> {"status", "config", "upstreams"}

Routing follows `routing.choose_variant` (canary / blue_green / shadow). In shadow mode
the copy to the other variant runs after the primary response is sent, with its own
timeout; its result (or failure) is only logged and never affects the primary answer.

Every upstream call is appended to a JSONL log (`Settings.gateway_log_path`), one line per
request: ts, variant, is_shadow, question_len, topic, topic_proba, top_score, latency_ms,
status, traffic_tag (from the `X-Traffic-Tag` header) and error. The drift report
(monitoring/drift.py) reads this log.

Run (port from PORT, default 8000; upstreams from RAG_V1_URL / RAG_V2_URL; initial config
from GATEWAY_MODE, CANARY_WEIGHT and ACTIVE_VARIANT):
  python -m llmops_recap.gateway.app
"""

import asyncio
import json
import logging
import os
import random
import threading
import time
import uuid
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

import httpx
from fastapi import BackgroundTasks, Body, FastAPI, Header
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, StringConstraints, ValidationError

from llmops_recap.config import Settings
from llmops_recap.gateway.routing import (
    VARIANTS,
    GatewayConfig,
    choose_variant,
    config_from_env,
)

logger = logging.getLogger(__name__)

MODEL_ID = "mlops-rag"
DEFAULT_PORT = 8000
DEFAULT_UPSTREAMS = {"v1": "http://localhost:8101", "v2": "http://localhost:8102"}
# The primary waits for the LLM answer; the shadow copy is cut short sooner.
PRIMARY_TIMEOUT_S = 120.0
SHADOW_TIMEOUT_S = 30.0


class AskRequest(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow")

    role: str
    # Plain string, or a list of parts such as {"type": "text", "text": "..."}.
    content: str | list[dict[str, Any]] | None = None


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = MODEL_ID
    messages: list[ChatMessage]
    stream: bool = False


@dataclass
class UpstreamResult:
    variant: str
    status: int
    latency_ms: float
    body: dict[str, Any] | None = None  # RagAnswer JSON when ok
    detail: Any = None  # error detail to return to the client (PT-BR message)

    @property
    def ok(self) -> bool:
        return self.status == 200 and self.body is not None


class RequestLog:
    """Append-only JSONL log; a lock keeps concurrent writes in one process line-atomic."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()

    def write(self, entry: dict[str, Any]) -> None:
        line = json.dumps(entry, ensure_ascii=False) + "\n"
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(line)


async def call_upstream(
    client: httpx.AsyncClient, base_url: str, variant: str, question: str, timeout: float
) -> UpstreamResult:
    """POST the question to one RAG variant; transport failures become 502/504 results."""
    start = time.perf_counter()

    def elapsed() -> float:
        return (time.perf_counter() - start) * 1000

    try:
        async with asyncio.timeout(timeout):
            resp = await client.post(
                f"{base_url}/ask", json={"question": question}, timeout=timeout
            )
    except (TimeoutError, httpx.TimeoutException):
        msg = f"A variante {variant} do RAG ({base_url}) não respondeu em {timeout:.0f} s."
        return UpstreamResult(variant, 504, elapsed(), detail=msg)
    except httpx.HTTPError as exc:
        msg = (
            f"A variante {variant} do RAG está inacessível em {base_url} "
            f"({type(exc).__name__}). Verifique se o serviço rag-{variant} está no ar."
        )
        return UpstreamResult(variant, 502, elapsed(), detail=msg)

    latency = elapsed()
    try:
        body = resp.json()
    except ValueError:
        body = None
    if resp.status_code == 200:
        if isinstance(body, dict):
            return UpstreamResult(variant, 200, latency, body=body)
        msg = f"A variante {variant} do RAG devolveu uma resposta que não é JSON válido."
        return UpstreamResult(variant, 502, latency, detail=msg)
    # Pass the upstream error through (e.g. 503 with the LLM provider message).
    detail = body.get("detail") if isinstance(body, dict) else None
    if detail is None:
        detail = resp.text or f"A variante {variant} do RAG respondeu HTTP {resp.status_code}."
    return UpstreamResult(variant, resp.status_code, latency, detail=detail)


def log_entry(
    result: UpstreamResult, *, question: str, is_shadow: bool, traffic_tag: str | None
) -> dict[str, Any]:
    body = result.body if result.ok else {}
    scores = [
        hit["score"]
        for hit in body.get("hits") or []
        if isinstance(hit, dict) and isinstance(hit.get("score"), int | float)
    ]
    return {
        "ts": datetime.now(UTC).isoformat(),
        "variant": result.variant,
        "is_shadow": is_shadow,
        "question_len": len(question),
        "topic": body.get("topic"),
        "topic_proba": body.get("topic_proba"),
        "top_score": max(scores) if scores else None,
        "latency_ms": round(result.latency_ms, 1),
        "status": result.status,
        "traffic_tag": traffic_tag,
        "error": None if result.ok else str(result.detail),
    }


def format_chat_content(answer: dict[str, Any]) -> str:
    """Answer text followed by the numbered sources (same numbering as the `[n]` citations)."""
    text = str(answer.get("answer") or "").strip()
    sources = [f"- [{i}] {hit.get('source')}" for i, hit in enumerate(answer.get("hits") or [], 1)]
    if sources:
        text += "\n\nFontes:\n" + "\n".join(sources)
    return text


def last_user_message(messages: list[ChatMessage]) -> str:
    for message in reversed(messages):
        if message.role != "user":
            continue
        content = message.content
        if isinstance(content, list):
            content = " ".join(
                str(part.get("text", "")) for part in content if part.get("type") == "text"
            )
        if content and content.strip():
            return content.strip()
    return ""


def openai_error(message: Any, err_type: str, code: int) -> dict[str, Any]:
    return {"error": {"message": str(message), "type": err_type, "code": code}}


async def sse_chunks(
    completion_id: str, created: int, content: str, variant: str
) -> AsyncIterator[str]:
    """One content chunk, a final chunk with finish_reason "stop", then `data: [DONE]`."""
    base = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": MODEL_ID,
        "variant": variant,
    }
    chunks = [
        {
            **base,
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": content},
                    "finish_reason": None,
                }
            ],
        },
        {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
    ]
    for chunk in chunks:
        yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
    yield "data: [DONE]\n\n"


def create_app(
    upstreams: dict[str, str],
    cfg: GatewayConfig,
    log_path: Path,
    http_client: httpx.AsyncClient | None = None,
    *,
    rng: Callable[[], float] = random.random,
) -> FastAPI:
    """Gateway app; `rng` (uniform draw in [0, 1)) is injectable for deterministic tests."""
    missing = [v for v in VARIANTS if v not in upstreams]
    if missing:
        raise ValueError(f"Missing upstream URL for variant(s): {', '.join(missing)}")
    urls = {variant: url.rstrip("/") for variant, url in upstreams.items()}
    owns_client = http_client is None
    client = http_client or httpx.AsyncClient()
    request_log = RequestLog(Path(log_path))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        if owns_client:
            await client.aclose()

    app = FastAPI(title="LLMOps deploy gateway", lifespan=lifespan)
    app.state.config = cfg

    async def run_shadow(variant: str, question: str, traffic_tag: str | None) -> None:
        try:
            result = await call_upstream(client, urls[variant], variant, question, SHADOW_TIMEOUT_S)
            if not result.ok:
                logger.warning("Shadow request to %s failed: %s", variant, result.detail)
            request_log.write(
                log_entry(result, question=question, is_shadow=True, traffic_tag=traffic_tag)
            )
        except Exception:  # noqa: BLE001 - the shadow must never break anything
            logger.exception("Shadow request to %s failed", variant)

    async def route(
        question: str, traffic_tag: str | None, background: BackgroundTasks
    ) -> UpstreamResult:
        primary, shadow = choose_variant(app.state.config, rng())
        result = await call_upstream(client, urls[primary], primary, question, PRIMARY_TIMEOUT_S)
        request_log.write(
            log_entry(result, question=question, is_shadow=False, traffic_tag=traffic_tag)
        )
        if shadow:
            # Runs after the primary response has been sent.
            background.add_task(run_shadow, shadow, question, traffic_tag)
        return result

    @app.post("/ask")
    async def ask(
        body: AskRequest,
        background: BackgroundTasks,
        x_traffic_tag: Annotated[str | None, Header()] = None,
    ) -> JSONResponse:
        result = await route(body.question, x_traffic_tag, background)
        headers = {"X-Variant": result.variant}
        if result.ok:
            return JSONResponse(result.body, headers=headers)
        return JSONResponse({"detail": result.detail}, status_code=result.status, headers=headers)

    @app.get("/admin/config")
    def get_config() -> dict[str, Any]:
        return app.state.config.model_dump()

    @app.put("/admin/config")
    def put_config(update: Annotated[dict[str, Any], Body()]) -> JSONResponse:
        current: GatewayConfig = app.state.config
        try:
            new = GatewayConfig.model_validate({**current.model_dump(), **update})
        except ValidationError as exc:
            logger.warning("Rejected gateway config update %s: %s", update, exc)
            return JSONResponse(
                {"detail": json.loads(exc.json(include_url=False))}, status_code=422
            )
        app.state.config = new
        logger.info("Gateway config changed: %s -> %s", current.model_dump(), new.model_dump())
        return JSONResponse(new.model_dump())

    @app.get("/v1/models")
    def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [{"id": MODEL_ID, "object": "model", "created": 0, "owned_by": "llmops-recap"}],
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(
        body: ChatRequest,
        background: BackgroundTasks,
        x_traffic_tag: Annotated[str | None, Header()] = None,
    ):
        question = last_user_message(body.messages)
        if not question:
            return JSONResponse(
                openai_error(
                    "Nenhuma mensagem do usuário com texto.", "invalid_request_error", 422
                ),
                status_code=422,
            )
        result = await route(question, x_traffic_tag, background)
        headers = {"X-Variant": result.variant}
        if not result.ok:
            return JSONResponse(
                openai_error(result.detail, "upstream_error", result.status),
                status_code=result.status,
                headers=headers,
            )
        content = format_chat_content(result.body)
        completion_id = f"chatcmpl-{uuid.uuid4().hex}"
        created = int(time.time())
        if body.stream:
            return StreamingResponse(
                sse_chunks(completion_id, created, content, result.variant),
                media_type="text/event-stream",
                headers=headers,
            )
        return JSONResponse(
            {
                "id": completion_id,
                "object": "chat.completion",
                "created": created,
                "model": MODEL_ID,
                "variant": result.variant,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            },
            headers=headers,
        )

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "config": app.state.config.model_dump(), "upstreams": urls}

    return app


def upstreams_from_env(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    env = os.environ if environ is None else environ
    return {
        variant: env.get(f"RAG_{variant.upper()}_URL") or default
        for variant, default in DEFAULT_UPSTREAMS.items()
    }


def main() -> None:
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    settings = Settings()
    cfg = config_from_env()
    upstreams = upstreams_from_env()
    logger.info("Gateway config %s, upstreams %s", cfg.model_dump(), upstreams)
    app = create_app(upstreams, cfg, Path(settings.gateway_log_path))
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", DEFAULT_PORT))
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
