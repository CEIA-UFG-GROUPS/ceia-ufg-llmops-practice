import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from llmops_recap.gateway import app as gateway_app
from llmops_recap.gateway.app import create_app
from llmops_recap.gateway.routing import GatewayConfig

UPSTREAMS = {"v1": "http://rag-v1.local", "v2": "http://rag-v2.local/"}
HOST_TO_VARIANT = {"rag-v1.local": "v1", "rag-v2.local": "v2"}


def rag_answer(variant: str, question: str) -> dict:
    return {
        "answer": f"Resposta {variant} para: {question}",
        "variant": variant,
        "topic": "dvc",
        "topic_proba": 0.9,
        "hits": [
            {"chunk_id": "c1", "text": "t1", "source": "dvc/a.md", "topic": "dvc", "score": 0.8},
            {"chunk_id": "c2", "text": "t2", "source": "dvc/b.md", "topic": "dvc", "score": 0.6},
        ],
        "latency_ms": 12.0,
        "provider": "openai",
        "model": "fake-model",
    }


def ok_handler(variant: str):
    def handler(request: httpx.Request) -> httpx.Response:
        question = json.loads(request.content)["question"]
        return httpx.Response(200, json=rag_answer(variant, question))

    return handler


def down_handler(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("connection refused", request=request)


@pytest.fixture
def make_client(tmp_path):
    """TestClient for a gateway whose upstreams are MockTransport handlers (no network)."""

    def make(cfg: GatewayConfig | None = None, **handlers):
        calls: list[tuple[str, str]] = []
        routes = {"v1": ok_handler("v1"), "v2": ok_handler("v2"), **handlers}

        async def dispatch(request: httpx.Request) -> httpx.Response:
            variant = HOST_TO_VARIANT[request.url.host]
            calls.append((variant, request.url.path))
            result = routes[variant](request)
            if asyncio.iscoroutine(result):
                result = await result
            return result

        http_client = httpx.AsyncClient(transport=httpx.MockTransport(dispatch))
        log_path = tmp_path / "logs" / "requests.jsonl"
        # rng 0.99 -> with the default canary weight (10) every request goes to v1.
        app = create_app(
            UPSTREAMS, cfg or GatewayConfig(), log_path, http_client=http_client, rng=lambda: 0.99
        )
        client = TestClient(app)
        client.calls = calls
        client.log_path = log_path
        return client

    return make


def read_log(client) -> list[dict]:
    lines = client.log_path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


@pytest.fixture
def client(make_client):
    return make_client()


@pytest.fixture
def client_shadow_v2_down(make_client):
    return make_client(GatewayConfig(mode="shadow", active="v1"), v2=down_handler)


def test_ask_proxies_to_chosen_variant(make_client):
    client = make_client(GatewayConfig(canary_weight=100))
    r = client.post("/ask", json={"question": "o que é dvc?"})
    assert r.status_code == 200
    assert r.headers["X-Variant"] == "v2"
    assert r.json()["answer"] == "Resposta v2 para: o que é dvc?"
    assert client.calls == [("v2", "/ask")]


def test_empty_question_422(client):
    assert client.post("/ask", json={"question": "  "}).status_code == 422
    assert client.calls == []


def test_get_config_defaults(client):
    assert client.get("/admin/config").json() == {
        "mode": "canary",
        "canary_weight": 10,
        "active": "v1",
    }


def test_invalid_put_keeps_config(client):
    assert client.put("/admin/config", json={"canary_weight": 150}).status_code == 422
    assert client.get("/admin/config").json()["canary_weight"] == 10
    assert client.put("/admin/config", json={"mode": "rolling"}).status_code == 422
    assert client.put("/admin/config", json={"weight": 50}).status_code == 422
    assert client.get("/admin/config").json() == GatewayConfig().model_dump()


def test_partial_put_merges_with_current(client):
    r = client.put("/admin/config", json={"canary_weight": 50})
    assert r.status_code == 200
    assert r.json() == {"mode": "canary", "canary_weight": 50, "active": "v1"}
    r = client.put("/admin/config", json={"mode": "blue_green", "active": "v2"})
    assert r.json() == {"mode": "blue_green", "canary_weight": 50, "active": "v2"}
    assert client.get("/admin/config").json() == r.json()


def test_blue_green_switch_flips_traffic(client):
    client.put("/admin/config", json={"mode": "blue_green", "active": "v1"})
    assert {client.post("/ask", json={"question": "q"}).headers["X-Variant"] for _ in range(5)} == {
        "v1"
    }
    client.put("/admin/config", json={"active": "v2"})
    assert {client.post("/ask", json={"question": "q"}).headers["X-Variant"] for _ in range(5)} == {
        "v2"
    }


def test_shadow_failure_does_not_affect_primary(client_shadow_v2_down):
    r = client_shadow_v2_down.post("/ask", json={"question": "q"})
    assert r.status_code == 200
    assert r.headers["X-Variant"] == "v1"
    entries = read_log(client_shadow_v2_down)
    primary, shadow = entries
    assert (primary["variant"], primary["is_shadow"], primary["status"]) == ("v1", False, 200)
    assert (shadow["variant"], shadow["is_shadow"], shadow["status"]) == ("v2", True, 502)
    assert "v2" in shadow["error"]


def test_shadow_success_is_logged_not_returned(make_client):
    client = make_client(GatewayConfig(mode="shadow", active="v2"))
    r = client.post("/ask", json={"question": "q"})
    assert r.headers["X-Variant"] == "v2" and r.json()["variant"] == "v2"
    assert client.calls == [("v2", "/ask"), ("v1", "/ask")]
    shadow = read_log(client)[1]
    assert shadow["is_shadow"] is True and shadow["variant"] == "v1" and shadow["status"] == 200
    assert shadow["top_score"] == 0.8


def test_shadow_timeout_is_logged(make_client, monkeypatch):
    monkeypatch.setattr(gateway_app, "SHADOW_TIMEOUT_S", 0.05)

    async def slow(request):
        await asyncio.sleep(5)
        return httpx.Response(200, json=rag_answer("v2", "q"))

    client = make_client(GatewayConfig(mode="shadow", active="v1"), v2=slow)
    r = client.post("/ask", json={"question": "q"})
    assert r.status_code == 200 and r.headers["X-Variant"] == "v1"
    shadow = read_log(client)[1]
    assert shadow["is_shadow"] is True and shadow["status"] == 504


def test_upstream_503_passed_through(make_client):
    def failing(request):
        return httpx.Response(
            503, json={"detail": "Provider openai sem cota; troque LLM_PROVIDER."}
        )

    client = make_client(GatewayConfig(canary_weight=0), v1=failing)
    r = client.post("/ask", json={"question": "q"})
    assert r.status_code == 503
    assert r.headers["X-Variant"] == "v1"
    assert r.json() == {"detail": "Provider openai sem cota; troque LLM_PROVIDER."}
    entry = read_log(client)[0]
    assert entry["status"] == 503 and "LLM_PROVIDER" in entry["error"]


def test_upstream_unreachable_502(make_client):
    client = make_client(GatewayConfig(mode="blue_green", active="v2"), v2=down_handler)
    r = client.post("/ask", json={"question": "q"})
    assert r.status_code == 502
    assert "v2" in r.json()["detail"] and "inacessível" in r.json()["detail"]


def test_request_is_logged(client):
    client.post("/ask", json={"question": "o que é dvc?"})
    (entry,) = read_log(client)
    assert set(entry) == {
        "ts",
        "variant",
        "is_shadow",
        "question_len",
        "topic",
        "topic_proba",
        "top_score",
        "latency_ms",
        "status",
        "traffic_tag",
        "error",
    }
    assert entry["variant"] == "v1" and entry["is_shadow"] is False
    assert entry["question_len"] == len("o que é dvc?")
    assert (entry["topic"], entry["topic_proba"], entry["top_score"]) == ("dvc", 0.9, 0.8)
    assert entry["status"] == 200 and entry["error"] is None
    assert entry["latency_ms"] >= 0


def test_traffic_tag_logged(client):
    client.post("/ask", json={"question": "q"}, headers={"X-Traffic-Tag": "reference"})
    client.post("/ask", json={"question": "q"})
    tagged, untagged = read_log(client)
    assert tagged["traffic_tag"] == "reference"
    assert untagged["traffic_tag"] is None


def test_list_models(client):
    data = client.get("/v1/models").json()["data"]
    assert [m["id"] for m in data] == ["mlops-rag"]


def chat(client, stream: bool, messages=None, **kwargs):
    messages = messages or [{"role": "user", "content": "q"}]
    return client.post(
        "/v1/chat/completions",
        json={"model": "mlops-rag", "stream": stream, "messages": messages},
        **kwargs,
    )


def test_openai_non_stream(client):
    r = chat(client, stream=False)
    assert r.status_code == 200 and r.headers["X-Variant"] == "v1"
    body = r.json()
    assert body["object"] == "chat.completion" and body["model"] == "mlops-rag"
    assert body["variant"] == "v1"
    choice = body["choices"][0]
    assert choice["finish_reason"] == "stop" and choice["message"]["role"] == "assistant"
    assert choice["message"]["content"] == (
        "Resposta v1 para: q\n\nFontes:\n- [1] dvc/a.md\n- [2] dvc/b.md"
    )


def test_openai_stream_ends_with_done(client):
    body = chat(client, stream=True).text
    assert body.strip().endswith("data: [DONE]")


def test_openai_stream_chunk_shape(client):
    r = chat(client, stream=True)
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    assert r.headers["X-Variant"] == "v1"
    events = [block for block in r.text.split("\n\n") if block.strip()]
    assert all(e.startswith("data: ") for e in events)
    assert events[-1] == "data: [DONE]"
    chunks = [json.loads(e.removeprefix("data: ")) for e in events[:-1]]
    assert len(chunks) == 2
    assert {c["object"] for c in chunks} == {"chat.completion.chunk"}
    assert len({c["id"] for c in chunks}) == 1
    content = chunks[0]["choices"][0]["delta"]["content"]
    assert content.startswith("Resposta v1 para: q") and "Fontes:\n- [1] dvc/a.md" in content
    assert chunks[0]["choices"][0]["finish_reason"] is None
    assert chunks[1]["choices"][0] == {"index": 0, "delta": {}, "finish_reason": "stop"}


def test_chat_uses_last_user_message(client):
    messages = [
        {"role": "system", "content": "seja breve"},
        {"role": "user", "content": "primeira"},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": [{"type": "text", "text": "segunda pergunta"}]},
    ]
    r = chat(client, stream=False, messages=messages)
    assert r.json()["choices"][0]["message"]["content"].startswith(
        "Resposta v1 para: segunda pergunta"
    )


def test_chat_without_user_message_422(client):
    r = chat(client, stream=False, messages=[{"role": "system", "content": "x"}])
    assert r.status_code == 422 and client.calls == []


def test_chat_upstream_error_uses_openai_error_shape(make_client):
    def failing(request):
        return httpx.Response(503, json={"detail": "sem cota; troque LLM_PROVIDER"})

    client = make_client(v1=failing)
    for stream in (False, True):
        r = chat(client, stream=stream)
        assert r.status_code == 503
        assert r.json()["error"]["message"] == "sem cota; troque LLM_PROVIDER"


def test_chat_traffic_tag_logged(client):
    chat(client, stream=True, headers={"X-Traffic-Tag": "current"})
    assert read_log(client)[0]["traffic_tag"] == "current"


def test_upstreams_from_env():
    env = {"RAG_V2_URL": "http://rag-v2:8102"}
    assert gateway_app.upstreams_from_env(env) == {
        "v1": "http://localhost:8101",
        "v2": "http://rag-v2:8102",
    }
