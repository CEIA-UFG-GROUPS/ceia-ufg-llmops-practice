import numpy as np
import pytest

from llmops_recap.config import Settings
from llmops_recap.rag import pipeline as pipeline_mod
from llmops_recap.rag.pipeline import RagPipeline
from llmops_recap.rag.prompts import PROMPTS


class FakeClassifier:
    """sklearn-like classifier that always predicts `topic` with probability `proba`.

    The remaining mass is split over 9 other classes, so `topic` stays the argmax
    for any `proba` > 0.1.
    """

    N_OTHERS = 9

    def __init__(self, topic: str, proba: float) -> None:
        self.classes_ = np.array([topic, *(f"other-{i}" for i in range(self.N_OTHERS))])
        self.proba = proba

    def predict_proba(self, questions):
        rest = (1 - self.proba) / self.N_OTHERS
        return np.array([[self.proba, *[rest] * self.N_OTHERS] for _ in questions])


@pytest.fixture
def search_calls(monkeypatch):
    """Spy on `search`: records the `topic` of every call, then runs the real search."""
    calls: list[str | None] = []
    real_search = pipeline_mod.search

    def spy(query, **kwargs):
        calls.append(kwargs.get("topic"))
        return real_search(query, **kwargs)

    monkeypatch.setattr(pipeline_mod, "search", spy)
    return calls


@pytest.fixture
def no_feature_store(monkeypatch):
    def unavailable(chunk_ids, repo_path=None):
        raise RuntimeError("feature store not materialized")

    monkeypatch.setattr(pipeline_mod, "get_online_stats", unavailable)


@pytest.fixture
def make_pipeline(index_with_10_chunks, fake_client_returning, no_feature_store):
    """Build a RagPipeline over the in-memory 10-chunk index with fake LLM/classifier."""

    def make(classifier=None, *, llm_client=None, answer="resposta", variant="v1", **kwargs):
        """`classifier=(topic, proba)` builds a FakeClassifier; None disables the filter."""
        if isinstance(classifier, tuple):
            classifier = FakeClassifier(*classifier)
        settings = Settings(qdrant_collection=index_with_10_chunks.collection, rag_variant=variant)
        return RagPipeline(
            settings,
            embedder=index_with_10_chunks.embedder,
            qdrant=index_with_10_chunks.client,
            classifier=classifier,
            llm_client=llm_client or fake_client_returning(answer),
            prompt_template=PROMPTS[variant],
            **kwargs,
        )

    return make
