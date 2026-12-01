import logging

import pytest
from fastapi.testclient import TestClient

from llmops_recap.config import Settings
from llmops_recap.evaluation.evaluate import build_eval_pipeline
from llmops_recap.index.store import export_embeddings
from llmops_recap.rag import pipeline as pipeline_mod
from llmops_recap.rag import service
from llmops_recap.rag.prompts import PROMPTS
from llmops_recap.rag.service import build_pipeline_from_settings, create_app


@pytest.fixture
def client(make_pipeline):
    return TestClient(create_app(make_pipeline(("dvc", 0.9), answer="DVC versiona dados.")))


@pytest.fixture
def client_with_failing_llm(make_pipeline, fake_client_with_status):
    pipeline = make_pipeline(None, llm_client=fake_client_with_status(429, "quota"))
    return TestClient(create_app(pipeline))


def test_ask_returns_rag_answer(client):
    r = client.post("/ask", json={"question": "o que é dvc?"})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "DVC versiona dados."
    assert body["variant"] == "v1" and body["topic"] == "dvc"
    assert body["hits"] and {"chunk_id", "text", "source", "topic", "score"} <= set(body["hits"][0])


def test_llm_error_maps_to_503(client_with_failing_llm):
    r = client_with_failing_llm.post("/ask", json={"question": "o que é dvc?"})
    assert r.status_code == 503 and "LLM_PROVIDER" in r.json()["detail"]
    assert "openai" in r.json()["detail"]


def test_missing_api_key_maps_to_503(index_with_10_chunks, no_feature_store):
    # No injected client and no OPENAI_API_KEY: the client can't even be built.
    pipeline = pipeline_mod.RagPipeline(
        Settings(qdrant_collection=index_with_10_chunks.collection),
        embedder=index_with_10_chunks.embedder,
        qdrant=index_with_10_chunks.client,
        classifier=None,
        prompt_template=PROMPTS["v1"],
    )
    r = TestClient(create_app(pipeline)).post("/ask", json={"question": "o que é dvc?"})
    assert r.status_code == 503 and "OPENAI_API_KEY" in r.json()["detail"]


@pytest.mark.parametrize("question", ["", "   "])
def test_empty_question_422(client, question):
    assert client.post("/ask", json={"question": question}).status_code == 422


def test_missing_question_422(client):
    assert client.post("/ask", json={}).status_code == 422


def test_health(client):
    assert client.get("/health").json() == {
        "status": "ok",
        "variant": "v1",
        "provider": "openai",
        "model": "gpt-4.1-mini",
    }


@pytest.fixture
def offline_registry(monkeypatch):
    """No champion classifier in MLflow; prompts come from the local fallback."""

    def no_champion(*, settings=None):
        raise RuntimeError("Registered model alias champion not found")

    monkeypatch.setattr(service, "load_champion_classifier", no_champion)
    monkeypatch.setattr(
        pipeline_mod, "load_prompt", lambda variant, settings=None: PROMPTS[variant]
    )


def test_factory_without_classifier_runs_unfiltered(
    index_with_10_chunks, offline_registry, no_feature_store, search_calls, caplog, monkeypatch
):
    settings = Settings(
        qdrant_collection=index_with_10_chunks.collection,
        mlflow_tracking_uri="sqlite:///unused.db",
        rag_variant="v2",
    )
    with caplog.at_level(logging.WARNING, logger=service.__name__):
        pipeline = build_pipeline_from_settings(
            settings, embedder=index_with_10_chunks.embedder, qdrant=index_with_10_chunks.client
        )
    assert pipeline.classifier is None
    assert "without topic filter" in caplog.text
    assert pipeline.prompt_template == PROMPTS["v2"]

    monkeypatch.setattr(pipeline_mod, "chat", lambda messages, settings, client=None: "ok")
    result = pipeline.answer("o que é dvc?")
    assert result.topic is None and result.topic_proba == 0.0
    assert search_calls == [None]


def test_factory_down_mlflow_server_fails_fast(index_with_10_chunks, offline_registry, monkeypatch):
    def down(uri, timeout=2.0):
        raise ConnectionRefusedError("connection refused")

    monkeypatch.setattr(service, "check_server", down)
    pipeline = build_pipeline_from_settings(
        Settings(qdrant_collection=index_with_10_chunks.collection),
        embedder=index_with_10_chunks.embedder,
        qdrant=index_with_10_chunks.client,
    )
    assert pipeline.classifier is None


def test_eval_pipeline_loads_embeddings_in_memory(
    tmp_path, chunks_df, fake_embedder, offline_registry
):
    path = tmp_path / "embeddings.parquet"
    export_embeddings(chunks_df, fake_embedder, path)
    settings = Settings(qdrant_collection="docs", mlflow_tracking_uri="sqlite:///unused.db")
    pipeline = build_eval_pipeline(
        settings, qdrant="memory", embeddings_path=path, embedder=fake_embedder
    )
    assert pipeline.qdrant.count("docs", exact=True).count == len(chunks_df)
    hits = pipeline._search(chunks_df["text"][0], None)
    assert hits[0].chunk_id == chunks_df["chunk_id"][0]


class SpyEmbedder:
    def __init__(self, inner) -> None:
        self.inner = inner
        self.dim = inner.dim
        self.calls: list[list[str]] = []

    def encode(self, texts):
        self.calls.append(list(texts))
        return self.inner.encode(texts)


def test_startup_warms_up_the_embedder(make_pipeline):
    pipeline = make_pipeline(None)
    pipeline.embedder = spy = SpyEmbedder(pipeline.embedder)
    app = create_app(pipeline)
    assert spy.calls == []
    with TestClient(app) as c:  # the context manager runs the lifespan
        assert spy.calls == [["warmup"]]
        assert c.get("/health").status_code == 200


def test_startup_fails_when_the_model_cannot_load(make_pipeline, caplog):
    class Broken:
        dim = 16

        def encode(self, texts):
            raise OSError("model not in cache")

    pipeline = make_pipeline(None)
    pipeline.embedder = Broken()
    with pytest.raises(OSError), TestClient(create_app(pipeline)):
        pass
    assert "make setup" in caplog.text
