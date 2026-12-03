import shutil
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from llmops_recap.features.store import (
    compute_chunk_stats,
    get_online_stats,
    load_definitions,
    main,
    materialize,
    rerank,
)
from llmops_recap.index.store import Hit

REPO = Path(__file__).resolve().parents[2] / "feature_repo"


def _chunks() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "chunk_id": ["c1", "c2", "c3"],
            "text": ["a" * 120, "b" * 300, "c" * 75],
            "source": ["mlflow/tracking.mdx", "shap/readme.md", "unknown-tool/x.md"],
            "topic": ["experiment-tracking", "explainability", "dvc"],
            "lang": ["en", "en", "en"],
            "updated_at": [date(2026, 11, 20), date(2025, 1, 1), date(2026, 12, 5)],
        }
    )


def test_rerank_prefers_quality_on_tie():
    hits = [Hit("a", "t", "s", "dvc", 0.8), Hit("b", "t", "s", "dvc", 0.8)]
    stats = pd.DataFrame(
        {
            "chunk_id": ["a", "b"],
            "source_quality": [0.2, 0.9],
            "freshness_days": [10, 10],
            "n_chars": [100, 100],
        }
    )
    assert [h.chunk_id for h in rerank(hits, stats)] == ["b", "a"]


def test_rerank_applies_formula_and_reorders():
    hits = [Hit("stale", "t", "s", "dvc", 0.90), Hit("fresh", "t", "s", "dvc", 0.85)]
    stats = pd.DataFrame(
        {
            "chunk_id": ["stale", "fresh"],
            "source_quality": [0.5, 0.5],
            "freshness_days": [1000, 0],
            "n_chars": [100, 100],
        }
    )
    out = {h.chunk_id: h.score for h in rerank(hits, stats)}
    # freshness is capped at 365 days -> decay factor 0.9
    assert out["stale"] == pytest.approx(0.90 * 1.05 * 0.9)
    assert out["fresh"] == pytest.approx(0.85 * 1.05)
    assert [h.chunk_id for h in rerank(hits, stats)] == ["fresh", "stale"]


def test_rerank_keeps_score_for_chunks_without_stats():
    hits = [Hit("known", "t", "s", "dvc", 0.5), Hit("missing", "t", "s", "dvc", 0.7)]
    stats = pd.DataFrame(
        {
            "chunk_id": ["known", "nulls"],
            "source_quality": [0.9, None],
            "freshness_days": [0, None],
            "n_chars": [100, None],
        }
    )
    out = {h.chunk_id: h.score for h in rerank(hits, stats)}
    assert out["missing"] == pytest.approx(0.7)
    # online lookups return nulls for unknown entities: also neutral
    null_hit = rerank([Hit("nulls", "t", "s", "dvc", 0.4)], stats)[0]
    assert null_hit.score == pytest.approx(0.4)
    assert rerank([], stats) == []


def test_compute_chunk_stats():
    stats = compute_chunk_stats(_chunks(), date(2026, 11, 30), repo_path=REPO)
    defs = load_definitions(REPO)
    assert list(stats["chunk_id"]) == ["c1", "c2", "c3"]
    assert list(stats["n_chars"]) == [120, 300, 75]
    assert list(stats["freshness_days"]) == [10, 698, 0]  # future dates clip to 0
    assert stats["source_quality"].tolist() == pytest.approx(
        [defs.SOURCE_QUALITY["mlflow"], defs.SOURCE_QUALITY["shap"], defs.DEFAULT_SOURCE_QUALITY]
    )
    assert str(stats[defs.EVENT_TIMESTAMP].dt.tz) == "UTC"


def test_source_quality_table():
    defs = load_definitions(REPO)
    assert defs.source_quality("kubernetes/overview.pt.md") == pytest.approx(0.9)
    assert defs.source_quality("cml/readme.md") == pytest.approx(0.6)
    assert defs.source_quality("nope/a.md") == defs.DEFAULT_SOURCE_QUALITY == 0.5
    assert all(0.0 <= q <= 1.0 for q in defs.SOURCE_QUALITY.values())


def test_feast_apply_and_online_roundtrip(tmp_path):
    repo = tmp_path / "feature_repo"
    shutil.copytree(REPO, repo, ignore=shutil.ignore_patterns("__pycache__", "data"))

    materialize(repo, chunks=_chunks(), today=date(2026, 11, 30))

    assert (tmp_path / "data" / "features" / "chunk_stats.parquet").exists()
    assert (tmp_path / "data" / "features" / "online_store.db").exists()
    online = get_online_stats(["c2", "c1", "ghost"], repo)
    assert list(online.columns) == ["chunk_id", "n_chars", "freshness_days", "source_quality"]
    rows = online.set_index("chunk_id")
    assert rows.loc["c1", "n_chars"] == 120
    assert rows.loc["c2", "freshness_days"] == 698
    assert rows.loc["c2", "source_quality"] == pytest.approx(0.6)
    assert pd.isna(rows.loc["ghost", "n_chars"])

    hits = [Hit("ghost", "t", "s", "dvc", 0.5), Hit("c1", "t", "s", "dvc", 0.5)]
    assert [h.chunk_id for h in rerank(hits, online)] == ["c1", "ghost"]


def test_cli_writes_offline_parquet(tmp_path, capsys):
    repo = tmp_path / "feature_repo"
    shutil.copytree(REPO, repo, ignore=shutil.ignore_patterns("__pycache__", "data"))
    chunks = tmp_path / "chunks.parquet"
    _chunks().to_parquet(chunks, index=False)

    main(["--chunks", str(chunks), "--repo", str(repo)])

    stats = pd.read_parquet(tmp_path / "data" / "features" / "chunk_stats.parquet")
    assert stats["chunk_id"].tolist() == ["c1", "c2", "c3"]
    assert "3 linhas de features" in capsys.readouterr().out
