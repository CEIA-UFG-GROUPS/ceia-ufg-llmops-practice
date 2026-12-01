import numpy as np
import pytest
from qdrant_client import QdrantClient

from llmops_recap.config import Settings
from llmops_recap.index import embeddings
from llmops_recap.index.embeddings import BgeM3Embedder, Embedder
from llmops_recap.index.store import (
    Hit,
    build_index,
    export_embeddings,
    load_embeddings,
    search,
)


def test_fake_embedder_satisfies_protocol(fake_embedder):
    assert isinstance(fake_embedder, Embedder)
    vectors = fake_embedder.encode(["a", "b", "a"])
    assert vectors.dtype == np.float32 and vectors.shape == (3, fake_embedder.dim)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, rtol=1e-5)
    np.testing.assert_array_equal(vectors[0], vectors[2])


def test_build_index_returns_point_count_and_recreates(chunks_df, fake_embedder):
    client = QdrantClient(":memory:")
    vectors = fake_embedder.encode(chunks_df["text"].tolist())
    assert build_index(chunks_df, vectors, client, "t") == 10
    # Rebuilding with fewer chunks replaces the collection instead of appending.
    assert build_index(chunks_df.head(4), vectors[:4], client, "t") == 4
    assert client.count("t").count == 4


def test_build_index_rejects_mismatched_shapes(chunks_df, fake_embedder):
    vectors = fake_embedder.encode(chunks_df["text"].tolist()[:3])
    with pytest.raises(ValueError, match="rows"):
        build_index(chunks_df, vectors, QdrantClient(":memory:"), "t")


def test_search_returns_k_hits_sorted(index_with_10_chunks):
    ix = index_with_10_chunks
    hits = search(
        "mlflow tracking", embedder=ix.embedder, client=ix.client, collection=ix.collection, k=3
    )
    assert len(hits) == 3
    assert all(isinstance(h, Hit) for h in hits)
    assert hits[0].score >= hits[1].score >= hits[2].score


def test_search_finds_exact_chunk_with_full_payload(index_with_10_chunks):
    ix = index_with_10_chunks
    row = ix.df.iloc[5]
    hits = search(row["text"], embedder=ix.embedder, client=ix.client, collection=ix.collection)
    top = hits[0]
    assert (top.chunk_id, top.text, top.source, top.topic) == (
        row["chunk_id"],
        row["text"],
        row["source"],
        row["topic"],
    )
    assert top.score == pytest.approx(1.0, abs=1e-5)


def test_topic_filter(index_with_10_chunks):
    ix = index_with_10_chunks
    hits = search(
        "x", embedder=ix.embedder, client=ix.client, collection=ix.collection, k=10, topic="dvc"
    )
    assert len(hits) == 4
    assert all(h.topic == "dvc" for h in hits)


def test_embeddings_roundtrip(tmp_path, chunks_df, fake_embedder):
    path = tmp_path / "index" / "embeddings.parquet"
    export_embeddings(chunks_df, fake_embedder, path)
    df, vectors = load_embeddings(path)
    assert vectors.shape == (10, fake_embedder.dim) and vectors.dtype == np.float32
    assert df["chunk_id"].tolist() == chunks_df["chunk_id"].tolist()
    assert "embedding" not in df.columns
    np.testing.assert_array_equal(vectors, fake_embedder.encode(chunks_df["text"].tolist()))


def test_bge_m3_is_lazy_and_resolves_auto_device(monkeypatch):
    monkeypatch.setattr(embeddings, "_cuda_available", lambda: False)
    embedder = BgeM3Embedder(Settings())
    assert embedder.dim == 1024
    assert embedder._model is None  # nothing loaded until the first encode
    assert embedder.device == "cpu"

    monkeypatch.setattr(embeddings, "_cuda_available", lambda: True)
    assert BgeM3Embedder(Settings()).device == "cuda"
    assert BgeM3Embedder(Settings(embedding_device="cpu")).device == "cpu"


@pytest.mark.integration
def test_bge_m3_real_model_encodes_normalized_vectors():
    """Downloads BAAI/bge-m3 (~2.3 GB) on first run."""
    vectors = BgeM3Embedder(Settings()).encode(["What is DVC?", "O que é o MLflow?"])
    assert vectors.shape == (2, 1024) and vectors.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, rtol=1e-4)
