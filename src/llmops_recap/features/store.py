"""Chunk features (size, freshness, source quality) in a Feast feature store, plus reranking.

Feast objects and the source-quality table live in `feature_repo/definitions.py`; this
module computes the offline parquet, applies the repo, materializes it to the SQLite online
store and reads features back for `rerank`.

Run (writes only the offline parquet; then `feast -c feature_repo apply` and
`feast -c feature_repo materialize-incremental <now>` do the rest, as in stage 02):
  python -m llmops_recap.features.store
"""

import importlib.util
import logging
import math
import os
from dataclasses import replace
from datetime import UTC, date, datetime
from functools import lru_cache
from pathlib import Path
from types import ModuleType

import pandas as pd

from llmops_recap.index.store import Hit

logger = logging.getLogger(__name__)

DEFAULT_REPO_PATH = "feature_repo"
DEFAULT_CHUNKS_PATH = Path("data/corpus/chunks.parquet")
FEATURE_VIEW = "chunk_stats"
FEATURES = ("n_chars", "freshness_days", "source_quality")
MAX_FRESHNESS_DAYS = 365

# Feast no longer phones home, but older releases read this; keep usage stats off.
os.environ.setdefault("FEAST_USAGE", "False")


@lru_cache(maxsize=8)
def _load_definitions_cached(definitions_file: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location("_feast_chunk_definitions", definitions_file)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load Feast definitions from {definitions_file}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_definitions(repo_path: str | Path = DEFAULT_REPO_PATH) -> ModuleType:
    """Import `<repo_path>/definitions.py` (Feast objects + source-quality table)."""
    return _load_definitions_cached(str((Path(repo_path) / "definitions.py").resolve()))


def compute_chunk_stats(
    df: pd.DataFrame,
    today: date,
    *,
    repo_path: str | Path = DEFAULT_REPO_PATH,
    event_timestamp: datetime | None = None,
) -> pd.DataFrame:
    """One row of features per chunk, with the event-timestamp column Feast requires.

    `freshness_days` = days since `updated_at` (never negative); `source_quality` comes from
    the fixed per-domain table in `definitions.py`.
    """
    defs = load_definitions(repo_path)
    ts = pd.Timestamp(event_timestamp or datetime.now(UTC))
    ts = ts.tz_localize(UTC) if ts.tzinfo is None else ts.tz_convert(UTC)
    updated = pd.to_datetime(df["updated_at"]).dt.tz_localize(None).dt.normalize()
    freshness = (pd.Timestamp(today) - updated).dt.days.clip(lower=0)
    return pd.DataFrame(
        {
            "chunk_id": df["chunk_id"].astype(str).to_numpy(),
            "n_chars": df["text"].str.len().astype("int64").to_numpy(),
            "freshness_days": freshness.astype("int64").to_numpy(),
            "source_quality": df["source"].map(defs.source_quality).astype("float32").to_numpy(),
            defs.EVENT_TIMESTAMP: pd.Series([ts] * len(df), dtype="datetime64[us, UTC]"),
        }
    )


def write_offline_stats(
    repo_path: str | Path = DEFAULT_REPO_PATH,
    *,
    chunks: pd.DataFrame | None = None,
    chunks_path: str | Path = DEFAULT_CHUNKS_PATH,
    today: date | None = None,
) -> Path:
    """Compute the chunk features and write the offline parquet the FeatureView reads."""
    defs = load_definitions(repo_path)
    if chunks is None:
        chunks = pd.read_parquet(chunks_path)
    stats = compute_chunk_stats(chunks, today or date.today(), repo_path=repo_path)
    out = Path(defs.CHUNK_STATS_PATH)
    out.parent.mkdir(parents=True, exist_ok=True)
    stats.to_parquet(out, index=False)
    logger.info("Wrote %d chunk stats rows to %s", len(stats), out)
    return out


def materialize(
    repo_path: str | Path = DEFAULT_REPO_PATH,
    *,
    chunks: pd.DataFrame | None = None,
    chunks_path: str | Path = DEFAULT_CHUNKS_PATH,
    today: date | None = None,
) -> None:
    """Write the offline parquet, `feast apply` the repo and materialize it incrementally."""
    from feast import FeatureStore

    defs = load_definitions(repo_path)
    write_offline_stats(repo_path, chunks=chunks, chunks_path=chunks_path, today=today)

    fs = FeatureStore(repo_path=str(Path(repo_path).resolve()))
    fs.apply([defs.chunk, defs.chunk_stats_source, defs.chunk_stats])
    fs.materialize_incremental(end_date=datetime.now(UTC))


def get_online_stats(
    chunk_ids: list[str], repo_path: str | Path = DEFAULT_REPO_PATH
) -> pd.DataFrame:
    """Online features for `chunk_ids` (unknown chunks come back with null features)."""
    from feast import FeatureStore

    fs = FeatureStore(repo_path=str(Path(repo_path).resolve()))
    response = fs.get_online_features(
        features=[f"{FEATURE_VIEW}:{name}" for name in FEATURES],
        entity_rows=[{"chunk_id": cid} for cid in chunk_ids],
    )
    return response.to_df()[["chunk_id", *FEATURES]]


def _number(value: object) -> float:
    """A finite float, or 0.0 for missing/NaN (0 makes both rerank multipliers neutral)."""
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0.0
    return number if math.isfinite(number) else 0.0


def rerank(hits: list[Hit], stats: pd.DataFrame) -> list[Hit]:
    """Boost by source quality, decay by staleness, and re-sort (stable on ties).

    score' = score * (1 + 0.1 * source_quality) * (1 - min(freshness_days, 365) / 3650)
    Hits without stats keep their original score.
    """
    by_id = stats.drop_duplicates("chunk_id", keep="last").set_index("chunk_id")
    reranked = []
    for hit in hits:
        if hit.chunk_id in by_id.index:
            row = by_id.loc[hit.chunk_id]
            quality = _number(row.get("source_quality"))
            freshness = max(_number(row.get("freshness_days")), 0.0)
        else:
            quality, freshness = 0.0, 0.0
        factor = (1 + 0.1 * quality) * (1 - min(freshness, MAX_FRESHNESS_DAYS) / 3650)
        reranked.append(replace(hit, score=hit.score * factor))
    return sorted(reranked, key=lambda h: h.score, reverse=True)


def main(argv: list[str] | None = None) -> None:
    """Write the offline parquet; `feast apply` / `feast materialize-incremental` come next."""
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description="Calcula as features por chunk e grava o parquet offline do Feast."
    )
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS_PATH)
    parser.add_argument("--repo", type=Path, default=Path(DEFAULT_REPO_PATH))
    args = parser.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # accents on any terminal locale
    if not args.chunks.exists():
        raise SystemExit(f"Erro: {args.chunks.as_posix()} não encontrado. Rode `dvc pull`.")
    out = write_offline_stats(args.repo, chunks_path=args.chunks)
    stats = pd.read_parquet(out)
    shown = out.relative_to(Path.cwd()) if out.is_relative_to(Path.cwd()) else out
    print(f"{len(stats)} linhas de features -> {shown.as_posix()}")
    with pd.option_context("display.width", 120):
        print(stats.head(3).to_string(index=False))
    print(
        f"Próximo passo: feast -c {args.repo.as_posix()} apply  e  "
        f"feast -c {args.repo.as_posix()} materialize-incremental <agora em ISO 8601>"
    )


if __name__ == "__main__":
    main()
