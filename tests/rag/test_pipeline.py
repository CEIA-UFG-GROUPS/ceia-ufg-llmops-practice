import logging
from types import SimpleNamespace

import pandas as pd
import pytest

from llmops_recap.index.store import Hit
from llmops_recap.llm import LLMError
from llmops_recap.rag import pipeline as pipeline_mod
from llmops_recap.rag.pipeline import RagAnswer, format_context


class RecordingLLM:
    """Minimal OpenAI-like client that records the messages it receives."""

    def __init__(self, reply: str = "ok") -> None:
        self.messages: list[list[dict]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
        self.reply = reply

    def _create(self, *, model, messages, temperature):
        self.messages.append(messages)
        message = SimpleNamespace(content=self.reply)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def test_low_confidence_topic_disables_filter(make_pipeline, search_calls):
    result = make_pipeline(("dvc", 0.3)).answer("o que é dvc?")
    assert search_calls == [None]
    assert result.topic == "dvc" and result.topic_proba == pytest.approx(0.3)
    assert {h.topic for h in result.hits} != {"dvc"}  # unfiltered: other topics too


def test_confident_topic_filters_search(make_pipeline, search_calls):
    result = make_pipeline(("dvc", 0.9)).answer("o que é dvc?")
    assert search_calls == ["dvc"]
    assert result.hits and {h.topic for h in result.hits} == {"dvc"}


def test_empty_filtered_result_falls_back(make_pipeline, search_calls):
    # No chunk has topic "mcp" in the fixture index.
    result = make_pipeline(("mcp", 0.95)).answer("o que é mcp?")
    assert search_calls == ["mcp", None]
    assert result.hits
    assert result.topic == "mcp"


def test_without_classifier_runs_unfiltered(make_pipeline, search_calls):
    result = make_pipeline(None).answer("o que é dvc?")
    assert search_calls == [None]
    assert result.topic is None and result.topic_proba == 0.0


def test_answer_fields_and_top_k(make_pipeline):
    result = make_pipeline(None, answer="DVC versiona dados.", variant="v2", k=3).answer("dvc?")
    assert isinstance(result, RagAnswer)
    assert result.answer == "DVC versiona dados."
    assert result.variant == "v2"
    assert result.provider == "openai" and result.model == "gpt-4.1-mini"
    assert len(result.hits) == 3
    assert result.latency_ms >= 0
    assert [h.score for h in result.hits] == sorted((h.score for h in result.hits), reverse=True)


def test_prompt_contains_numbered_context_and_question(make_pipeline):
    llm = RecordingLLM()
    result = make_pipeline(None, llm_client=llm, variant="v2", k=2).answer("como versionar?")
    (messages,) = llm.messages
    content = messages[-1]["content"]
    assert "como versionar?" in content
    assert f"[1] ({result.hits[0].source}) {result.hits[0].text}" in content
    assert f"[2] ({result.hits[1].source})" in content
    assert "Não sei com base na documentação disponível." in content


def test_format_context_numbers_from_one():
    hits = [Hit("a", "texto A", "dvc/a.md", "dvc", 0.9), Hit("b", "texto B", "k8s/b.md", "k", 0.5)]
    assert format_context(hits) == "[1] (dvc/a.md) texto A\n\n[2] (k8s/b.md) texto B"


def test_feature_store_unavailable_skips_rerank(make_pipeline, caplog):
    pipeline = make_pipeline(None)
    with caplog.at_level(logging.WARNING, logger=pipeline_mod.__name__):
        result = pipeline.answer("o que é dvc?")
    assert result.hits
    assert "skipping rerank" in caplog.text
    raw = pipeline._search("o que é dvc?", None)[: pipeline.k]
    assert [h.chunk_id for h in result.hits] == [h.chunk_id for h in raw]


def test_rerank_uses_online_features(make_pipeline, monkeypatch):
    pipeline = make_pipeline(None, k=3)
    candidates = pipeline._search("o que é dvc?", None)
    stats = pd.DataFrame({"chunk_id": [h.chunk_id for h in candidates]})
    seen = {}

    def online_stats(chunk_ids, repo_path=None):
        seen["ids"], seen["repo"] = chunk_ids, repo_path
        return stats

    def reverse_rerank(hits, df):
        assert df is stats
        return list(reversed(hits))

    monkeypatch.setattr(pipeline_mod, "get_online_stats", online_stats)
    monkeypatch.setattr(pipeline_mod, "rerank", reverse_rerank)
    result = pipeline.answer("o que é dvc?")
    # Reranking sees the whole candidate pool, then the top-k is cut.
    assert seen == {"ids": [h.chunk_id for h in candidates], "repo": "feature_repo"}
    assert [h.chunk_id for h in result.hits] == [h.chunk_id for h in candidates[::-1][:3]]


def test_rerank_skipped_when_feature_repo_is_none(make_pipeline, monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("feature store must not be queried")

    monkeypatch.setattr(pipeline_mod, "get_online_stats", fail)
    assert make_pipeline(None, feature_repo=None).answer("dvc?").hits


def test_llm_error_propagates(make_pipeline, fake_client_with_status):
    pipeline = make_pipeline(None, llm_client=fake_client_with_status(401, "bad key"))
    with pytest.raises(LLMError, match="LLM_PROVIDER"):
        pipeline.answer("o que é dvc?")
