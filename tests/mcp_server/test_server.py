"""MCP server tools through FastMCP's in-memory client (no network, no Docker).

The gateway is an `httpx.MockTransport` that keeps a GatewayConfig like the real
`PUT /admin/config` (merge + 422); Qdrant is in memory with the FakeEmbedder; MLflow is a
SQLite store in tmp_path.
"""

import json

import httpx
import pandas as pd
import pytest
from fastmcp import Client
from pydantic import ValidationError

from llmops_recap.config import Settings
from llmops_recap.gateway.routing import GatewayConfig
from llmops_recap.mcp_server.server import Backends, create_server

pytestmark = pytest.mark.anyio

TOOLS = {
    "ask",
    "search_docs",
    "list_runs",
    "get_model_version",
    "get_gateway_config",
    "set_gateway_config",
}


@pytest.fixture
def anyio_backend():
    return "asyncio"


class FakeGateway:
    """Stateful stand-in for the gateway's /ask and /admin/config endpoints."""

    def __init__(self) -> None:
        self.config = GatewayConfig()
        self.calls: list[tuple[str, str, object]] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        self.calls.append((request.method, request.url.path, body))
        if request.url.path == "/admin/config" and request.method == "GET":
            return httpx.Response(200, json=self.config.model_dump())
        if request.url.path == "/admin/config" and request.method == "PUT":
            try:
                self.config = GatewayConfig.model_validate({**self.config.model_dump(), **body})
            except ValidationError as exc:
                return httpx.Response(422, json={"detail": json.loads(exc.json())})
            return httpx.Response(200, json=self.config.model_dump())
        if request.url.path == "/ask":
            return httpx.Response(
                200,
                headers={"X-Variant": "v2"},
                json={
                    "answer": "DVC versiona dados [1].",
                    "variant": "v2",
                    "topic": "dvc",
                    "topic_proba": 0.9,
                    "hits": [
                        {
                            "chunk_id": "c1",
                            "text": "t",
                            "source": "dvc/a.md",
                            "topic": "dvc",
                            "score": 0.8,
                        },
                    ],
                    "latency_ms": 12.0,
                    "provider": "openai",
                    "model": "fake-model",
                },
            )
        return httpx.Response(404, json={"detail": "Not Found"})

    @property
    def puts(self) -> list:
        return [c for c in self.calls if c[0] == "PUT"]


@pytest.fixture
def gateway() -> FakeGateway:
    return FakeGateway()


@pytest.fixture
def make_client(gateway):
    def make(**backend_kwargs) -> Client:
        backends = Backends(
            backend_kwargs.pop("settings", None) or Settings(),
            gateway_url="http://gateway.local",
            gateway_transport=backend_kwargs.pop(
                "gateway_transport", httpx.MockTransport(gateway.handler)
            ),
            **backend_kwargs,
        )
        return Client(create_server(backends))

    return make


@pytest.fixture
async def mcp_client(make_client):
    async with make_client() as client:
        yield client


async def test_lists_six_tools(mcp_client):
    tools = await mcp_client.list_tools()
    assert {t.name for t in tools} == TOOLS
    assert all(t.description for t in tools)


async def test_set_invalid_weight_returns_error(mcp_client, gateway):
    res = await mcp_client.call_tool(
        "set_gateway_config", {"canary_weight": 150}, raise_on_error=False
    )
    assert res.is_error
    assert "canary_weight" in res.content[0].text
    assert gateway.puts == []  # validated before reaching the gateway
    assert gateway.config == GatewayConfig()


async def test_set_unknown_mode_returns_error(mcp_client, gateway):
    res = await mcp_client.call_tool("set_gateway_config", {"mode": "yolo"}, raise_on_error=False)
    assert res.is_error
    assert gateway.puts == []


async def test_set_nothing_returns_error(mcp_client):
    res = await mcp_client.call_tool("set_gateway_config", {}, raise_on_error=False)
    assert res.is_error


async def test_get_gateway_config(mcp_client, gateway):
    gateway.config = GatewayConfig(mode="shadow", active="v2")
    res = await mcp_client.call_tool("get_gateway_config", {})
    assert res.structured_content == {"mode": "shadow", "canary_weight": 10, "active": "v2"}


async def test_set_partial_config_puts_only_the_given_fields(mcp_client, gateway):
    res = await mcp_client.call_tool("set_gateway_config", {"canary_weight": 50})
    assert gateway.puts == [("PUT", "/admin/config", {"canary_weight": 50})]
    assert res.structured_content == {"mode": "canary", "canary_weight": 50, "active": "v1"}
    assert gateway.config.canary_weight == 50


async def test_gateway_422_becomes_tool_error(make_client):
    def reject(request: httpx.Request) -> httpx.Response:
        detail = [{"loc": ["body", "canary_weight"], "msg": "rejected by gateway"}]
        return httpx.Response(422, json={"detail": detail})

    async with make_client(gateway_transport=httpx.MockTransport(reject)) as client:
        res = await client.call_tool(
            "set_gateway_config", {"canary_weight": 30}, raise_on_error=False
        )
    assert res.is_error
    assert "422" in res.content[0].text and "rejected by gateway" in res.content[0].text


async def test_gateway_down_becomes_tool_error(make_client):
    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    async with make_client(gateway_transport=httpx.MockTransport(down)) as client:
        res = await client.call_tool("get_gateway_config", {}, raise_on_error=False)
    assert res.is_error
    assert "unreachable" in res.content[0].text


async def test_ask_goes_through_the_gateway(mcp_client, gateway):
    res = await mcp_client.call_tool("ask", {"question": "o que é dvc?"})
    assert gateway.calls == [("POST", "/ask", {"question": "o que é dvc?"})]
    data = res.structured_content
    assert data["variant"] == "v2"
    assert data["answer"].startswith("DVC")
    assert data["sources"] == [{"n": 1, "source": "dvc/a.md", "topic": "dvc", "score": 0.8}]


async def test_search_docs_uses_qdrant(make_client, index_with_10_chunks):
    idx = index_with_10_chunks
    async with make_client(
        settings=Settings(qdrant_collection=idx.collection),
        embedder=idx.embedder,
        qdrant=idx.client,
    ) as client:
        query = idx.df["text"].iloc[0]
        res = await client.call_tool("search_docs", {"query": query, "k": 3})
        hits = res.data
        assert len(hits) == 3
        assert hits[0]["chunk_id"] == idx.df["chunk_id"].iloc[0]
        assert hits[0]["score"] == pytest.approx(1.0, abs=1e-3)

        res = await client.call_tool("search_docs", {"query": query, "topic": "kubernetes"})
        assert {h["topic"] for h in res.data} == {"kubernetes"}

        res = await client.call_tool(
            "search_docs", {"query": query, "topic": "astrology"}, raise_on_error=False
        )
        assert res.is_error


@pytest.fixture
def champion(tmp_mlflow, tmp_path):
    """Topic classifier v1 registered with the `champion` alias in the tmp MLflow store."""
    from llmops_recap.classifier.train import train_topic_classifier
    from llmops_recap.tracking.registry import log_and_register_classifier

    rows = [
        {"question": q, "topic": t, "lang": "pt"}
        for t, words in {"dvc": "dvc push remote", "monitoring": "evidently drift"}.items()
        for q in (f"como usar {words}?", f"o que é {words}?", f"por que {words}?")
    ]
    png = tmp_path / "shap.png"
    png.write_bytes(b"\x89PNG\r\n\x1a\n")
    metrics = {"accuracy": 0.8, "fairness_gap": 0.1, "accuracy_by_topic": {"dvc": 0.9}}
    return log_and_register_classifier(train_topic_classifier(pd.DataFrame(rows)), metrics, png)


async def test_get_model_version_champion(make_client, champion):
    async with make_client() as client:
        res = await client.call_tool("get_model_version", {})
    data = res.structured_content
    assert data["name"] == "topic-classifier"
    assert data["version"] == champion
    assert "champion" in data["aliases"]
    assert data["metrics"] == {"accuracy": 0.8, "fairness_gap": 0.1}  # per-topic left out


async def test_get_model_version_unknown_alias_is_error(make_client, champion):
    async with make_client() as client:
        res = await client.call_tool("get_model_version", {"alias": "nope"}, raise_on_error=False)
    assert res.is_error
    assert "nope" in res.content[0].text


async def test_list_runs(make_client, champion):
    async with make_client() as client:
        res = await client.call_tool("list_runs", {"experiment": "topic-classifier"})
        assert len(res.data) == 1
        assert res.data[0]["metrics"]["accuracy"] == 0.8

        res = await client.call_tool("list_runs", {}, raise_on_error=False)  # no rag-eval yet
        assert res.is_error
        assert "topic-classifier" in res.content[0].text


async def test_mlflow_down_fails_fast(make_client, monkeypatch):
    # Nothing listens on port 9 (discard): check_server fails immediately.
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:9")
    async with make_client() as client:
        res = await client.call_tool("get_model_version", {}, raise_on_error=False)
    assert res.is_error
    assert "unreachable" in res.content[0].text


def test_warm_up_loads_the_embedder(fake_embedder):
    calls = []

    class Spy:
        dim = fake_embedder.dim

        def encode(self, texts):
            calls.append(list(texts))
            return fake_embedder.encode(texts)

    Backends(Settings(), embedder=Spy()).warm_up()
    assert calls == [["warmup"]]
