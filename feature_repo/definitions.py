"""Feast definitions for per-chunk features used to rerank retrieval hits.

The offline source is `data/features/chunk_stats.parquet` (sibling of this repo), written by
`llmops_recap.features.store.materialize` before `apply` + `materialize_incremental` (or,
by hand, by `python -m llmops_recap.features.store` before `feast apply`).
"""

from datetime import timedelta
from pathlib import Path

from feast import Entity, FeatureView, Field, FileSource, ValueType
from feast.types import Float32, Int64

FEATURES_DIR = Path(__file__).resolve().parent.parent / "data" / "features"
CHUNK_STATS_PATH = FEATURES_DIR / "chunk_stats.parquet"
EVENT_TIMESTAMP = "event_timestamp"

# Fixed quality prior per source domain (first path segment of `source`, i.e. the tool).
# Official reference docs score ~0.9; projects whose only snapshot is a README or
# examples score ~0.6; anything unknown falls back to DEFAULT_SOURCE_QUALITY.
SOURCE_QUALITY: dict[str, float] = {
    "kubernetes": 0.9,
    "mlflow": 0.9,
    "dvc": 0.9,
    "prefect": 0.9,
    "great-expectations": 0.9,
    "mcp": 0.9,
    "argo-rollouts": 0.9,
    "feast": 0.9,
    "vllm": 0.9,
    "evidently": 0.8,
    "cml": 0.6,
    "shap": 0.6,
}
DEFAULT_SOURCE_QUALITY = 0.5


def source_quality(source: str) -> float:
    """Quality prior for a chunk source path such as `mlflow/tracking.mdx`."""
    domain = source.replace("\\", "/").split("/", 1)[0].lower()
    return SOURCE_QUALITY.get(domain, DEFAULT_SOURCE_QUALITY)


chunk = Entity(
    name="chunk",
    join_keys=["chunk_id"],
    value_type=ValueType.STRING,
    description="A corpus chunk indexed in Qdrant.",
)

chunk_stats_source = FileSource(
    name="chunk_stats_source",
    path=str(CHUNK_STATS_PATH),
    timestamp_field=EVENT_TIMESTAMP,
)

chunk_stats = FeatureView(
    name="chunk_stats",
    entities=[chunk],
    # A stats snapshot stays valid for a year (matches the freshness cap used in rerank).
    ttl=timedelta(days=365),
    schema=[
        Field(name="n_chars", dtype=Int64),
        Field(name="freshness_days", dtype=Int64),
        Field(name="source_quality", dtype=Float32),
    ],
    source=chunk_stats_source,
    online=True,
    description="Size, freshness and source-quality prior of each chunk.",
)
