"""Qdrant vector index over corpus chunks, plus pre-computed embeddings on disk.

Usage:
  python -m llmops_recap.index.store export --chunks data/corpus/chunks.parquet \
      --out data/index/embeddings.parquet
  python -m llmops_recap.index.store load --embeddings data/index/embeddings.parquet
"""

import argparse
import logging
import time
import uuid
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

from llmops_recap.config import Settings
from llmops_recap.index.embeddings import Embedder

logger = logging.getLogger(__name__)

EMBEDDING_COLUMN = "embedding"
DEFAULT_EMBEDDINGS_PATH = Path("data/index/embeddings.parquet")
_UPSERT_BATCH = 256


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    text: str
    source: str
    topic: str
    score: float


def point_id(chunk_id: str) -> str:
    """Deterministic Qdrant point id (UUIDv5) for a chunk id."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"llmops-recap:chunk:{chunk_id}"))


def _json_value(value: Any) -> Any:
    """Make a DataFrame cell JSON-serializable for a Qdrant payload."""
    if isinstance(value, datetime | date | pd.Timestamp):
        return value.isoformat()
    if isinstance(value, np.generic):
        return value.item()
    return value


def build_index(
    df: pd.DataFrame, embeddings: np.ndarray, client: QdrantClient, collection: str
) -> int:
    """(Re)create `collection` with one point per chunk; payload = the chunk's columns.

    Returns the number of points in the collection.
    """
    if embeddings.ndim != 2 or embeddings.shape[0] != len(df):
        raise ValueError(
            f"embeddings has {embeddings.shape[0]} rows for {len(df)} chunks "
            f"(shape {embeddings.shape})"
        )
    if client.collection_exists(collection):
        client.delete_collection(collection)
    client.create_collection(
        collection,
        vectors_config=VectorParams(size=int(embeddings.shape[1]), distance=Distance.COSINE),
    )

    records = df.drop(columns=[EMBEDDING_COLUMN], errors="ignore").to_dict(orient="records")
    points = [
        PointStruct(
            id=point_id(record["chunk_id"]),
            vector=vector.astype(np.float32).tolist(),
            payload={key: _json_value(value) for key, value in record.items()},
        )
        for record, vector in zip(records, embeddings, strict=True)
    ]
    for start in range(0, len(points), _UPSERT_BATCH):
        client.upsert(collection, points=points[start : start + _UPSERT_BATCH], wait=True)
    return client.count(collection, exact=True).count


def export_embeddings(df: pd.DataFrame, embedder: Embedder, path: str | Path) -> None:
    """Encode every chunk text and write chunks + an `embedding` column to parquet."""
    vectors = embedder.encode(df["text"].tolist())
    out = df.copy()
    out[EMBEDDING_COLUMN] = list(np.asarray(vectors, dtype=np.float32))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)


def load_embeddings(path: str | Path) -> tuple[pd.DataFrame, np.ndarray]:
    """Read a parquet written by `export_embeddings` -> (chunks DataFrame, float32 matrix)."""
    df = pd.read_parquet(path)
    vectors = np.stack(df[EMBEDDING_COLUMN].to_numpy()).astype(np.float32)
    return df.drop(columns=[EMBEDDING_COLUMN]), vectors


def search(
    query: str,
    *,
    embedder: Embedder,
    client: QdrantClient,
    collection: str,
    k: int = 5,
    topic: str | None = None,
) -> list[Hit]:
    """Top-`k` chunks by cosine similarity, optionally restricted to one `topic`."""
    vector = embedder.encode([query])[0]
    query_filter = (
        Filter(must=[FieldCondition(key="topic", match=MatchValue(value=topic))])
        if topic is not None
        else None
    )
    response = client.query_points(
        collection,
        query=vector.tolist(),
        query_filter=query_filter,
        limit=k,
        with_payload=True,
    )
    return [
        Hit(
            chunk_id=p.payload["chunk_id"],
            text=p.payload["text"],
            source=p.payload["source"],
            topic=p.payload["topic"],
            score=float(p.score),
        )
        for p in response.points
    ]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Embed chunks and load them into Qdrant.")
    sub = parser.add_subparsers(dest="command", required=True)
    export = sub.add_parser("export", help="Embed chunks with BGE-M3 and write a parquet file.")
    export.add_argument("--chunks", type=Path, default=Path("data/corpus/chunks.parquet"))
    export.add_argument("--out", type=Path, default=DEFAULT_EMBEDDINGS_PATH)
    load = sub.add_parser("load", help="Load pre-computed embeddings into Qdrant.")
    load.add_argument("--embeddings", type=Path, default=DEFAULT_EMBEDDINGS_PATH)
    load.add_argument("--collection", default=None, help="Default: QDRANT_COLLECTION.")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    settings = Settings()
    if args.command == "export":
        from llmops_recap.index.embeddings import BgeM3Embedder

        df = pd.read_parquet(args.chunks)
        embedder = BgeM3Embedder(settings)
        started = time.perf_counter()
        export_embeddings(df, embedder, args.out)
        elapsed = time.perf_counter() - started
        print(f"{len(df)} chunks embedded on {embedder.device} in {elapsed:.1f}s -> {args.out}")
    else:
        collection = args.collection or settings.qdrant_collection
        df, vectors = load_embeddings(args.embeddings)
        client = QdrantClient(url=settings.qdrant_url)
        count = build_index(df, vectors, client, collection)
        print(f"{count} points loaded into {settings.qdrant_url} collection '{collection}'")


if __name__ == "__main__":
    main()
