import numpy as np
import pandas as pd
import pytest

from llmops_recap.pipelines import flows
from llmops_recap.rag.prompts import PROMPTS
from llmops_recap.tracking.registry import champion_version, load_prompt
from llmops_recap.validation.expectations import ValidationResult


@pytest.fixture
def fake_indexing(monkeypatch, chunks_df, fake_embedder, tmp_path):
    """Indexing flow with fake corpus, Feast and embeddings; records which steps ran."""
    calls: list[str] = []
    embeddings_file = tmp_path / "embeddings.parquet"
    embeddings_file.touch()
    vectors = fake_embedder.encode(chunks_df["text"].tolist())

    def fake_materialize(repo_path, *, chunks):
        calls.append("materialize")

    def fake_load_embeddings(path):
        calls.append("load_embeddings")
        # Shuffled on purpose: the flow must align vectors by chunk_id.
        order = np.arange(len(chunks_df))[::-1]
        return chunks_df.iloc[order].reset_index(drop=True), vectors[order]

    monkeypatch.setattr(flows, "load_corpus", lambda version, root: chunks_df.copy())
    monkeypatch.setattr(flows, "validate_chunks", lambda df: ValidationResult(success=True))
    monkeypatch.setattr(flows, "materialize", fake_materialize)
    monkeypatch.setattr(flows, "load_embeddings", fake_load_embeddings)
    monkeypatch.setattr(flows, "_make_embedder", lambda settings: fake_embedder)
    return {"calls": calls, "embeddings_path": str(embeddings_file)}


def test_indexing_flow_fails_on_invalid_chunks(fake_indexing, monkeypatch):
    failure = "column 'text': expect_column_value_lengths_to_be_between -> 3 unexpected value(s)"
    monkeypatch.setattr(
        flows, "validate_chunks", lambda df: ValidationResult(success=False, failures=[failure])
    )
    state = flows.indexing_flow(
        qdrant="memory", embeddings_path=fake_indexing["embeddings_path"], return_state=True
    )
    assert state.is_failed()
    error = state.result(raise_on_failure=False)
    assert isinstance(error, ValueError) and "column 'text'" in str(error)
    assert fake_indexing["calls"] == []  # nothing after validation ran


def test_indexing_flow_returns_point_count(fake_indexing):
    count = flows.indexing_flow(
        corpus_version="v1", qdrant="memory", embeddings_path=fake_indexing["embeddings_path"]
    )
    assert count == 10
    assert fake_indexing["calls"] == ["materialize", "load_embeddings"]


def test_indexing_flow_v2_computes_embeddings(fake_indexing):
    count = flows.indexing_flow(
        corpus_version="v2", qdrant="memory", embeddings_path=fake_indexing["embeddings_path"]
    )
    assert count == 10
    assert "load_embeddings" not in fake_indexing["calls"]


def test_align_precomputed_reorders_by_chunk_id(chunks_df):
    vectors = np.arange(len(chunks_df), dtype=np.float32)[:, None]
    shuffled = chunks_df.sample(frac=1, random_state=0)
    aligned = flows._align_precomputed(chunks_df, shuffled, vectors[shuffled.index.to_numpy()])
    assert aligned[:, 0].tolist() == list(range(len(chunks_df)))
    assert flows._align_precomputed(chunks_df.head(3), shuffled, vectors) is None


def test_training_flow_registers_model_and_prompts(tmp_mlflow, monkeypatch):
    words = {"dvc": "dvc push remote", "monitoring": "evidently drift report"}
    rows = [
        {"question": f"{prefix} {text}?", "topic": topic, "lang": "pt"}
        for topic, text in words.items()
        for prefix in ("como usar", "o que é", "por que usar", "quando usar", "onde ver")
    ]
    monkeypatch.setattr(flows, "load_topic_data", lambda path: pd.DataFrame(rows))

    def fake_shap(model, df, path):
        path.write_bytes(b"\x89PNG\r\n\x1a\n")
        return path

    monkeypatch.setattr(flows, "save_shap_summary", fake_shap)

    version = flows.training_flow()
    assert champion_version() == version
    assert load_prompt("v1") == PROMPTS["v1"]
    assert load_prompt("v2") == PROMPTS["v2"]
