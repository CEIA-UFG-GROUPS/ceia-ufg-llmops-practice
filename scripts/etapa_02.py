"""Stage 02 walkthrough: per-chunk features in Feast and feature-based reranking.

Run with `make etapa-02` (needs `data/corpus/chunks.parquet`, from `make etapa-01`).
Output is in PT-BR for the class.
"""

import sys

import pandas as pd

from llmops_recap.features.store import (
    DEFAULT_CHUNKS_PATH,
    DEFAULT_REPO_PATH,
    get_online_stats,
    load_definitions,
    materialize,
    rerank,
)
from llmops_recap.index.store import Hit

# Simulated retrieval scores (as if returned by Qdrant), close enough for features to matter.
SIMULATED_SCORES = (0.82, 0.81, 0.80, 0.79)


def title(text: str) -> None:
    print(f"\n=== {text} ===")


def show_definitions() -> None:
    title("1. Definições do feature repo (feature_repo/definitions.py)")
    defs = load_definitions(DEFAULT_REPO_PATH)
    print(f"  Entidade: {defs.chunk.name} (chave de junção: {defs.chunk.join_key})")
    fields = ", ".join(f"{f.name}: {f.dtype}" for f in defs.chunk_stats.schema)
    print(f"  FeatureView: {defs.chunk_stats.name} -> {fields}")
    offline = defs.CHUNK_STATS_PATH.relative_to(defs.FEATURES_DIR.parent.parent).as_posix()
    print(f"  Fonte offline: {offline}")
    print("  Online store: SQLite local (data/features/online_store.db)")
    print("  Qualidade por fonte (prior fixo por ferramenta):")
    for domain, quality in sorted(defs.SOURCE_QUALITY.items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"    {domain:<20} {quality:.1f}")
    print(f"    {'(demais)':<20} {defs.DEFAULT_SOURCE_QUALITY:.1f}")


def run_materialize() -> None:
    title("2. feast apply + materialize-incremental")
    print("  Calculando features, gravando o parquet offline e publicando no online store...")
    materialize(DEFAULT_REPO_PATH)
    print("  Pronto: registry e online store atualizados.")


def pick_examples(chunks: pd.DataFrame, n: int) -> pd.DataFrame:
    """One chunk per source domain, low-quality domains first, so reranking has work to do."""
    defs = load_definitions(DEFAULT_REPO_PATH)
    first = chunks.assign(domain=chunks["source"].str.split("/").str[0]).drop_duplicates("domain")
    first = first.assign(quality=first["source"].map(defs.source_quality))
    return first.sort_values(["quality", "domain"]).head(n)


def show_online(chunks: pd.DataFrame) -> None:
    title("3. Features online de 3 chunks (FeatureStore.get_online_features)")
    sample = pick_examples(chunks, 3)
    online = get_online_stats(sample["chunk_id"].tolist(), DEFAULT_REPO_PATH)
    view = online.merge(sample[["chunk_id", "source"]], on="chunk_id")
    with pd.option_context("display.width", 120):
        print(view.to_string(index=False))


def show_rerank(chunks: pd.DataFrame) -> None:
    title("4. Reranking com as features (antes -> depois)")
    print("  score' = score * (1 + 0.1*source_quality) * (1 - min(freshness_days, 365)/3650)")
    sample = pick_examples(chunks, len(SIMULATED_SCORES))
    hits = [
        Hit(row.chunk_id, row.text, row.source, row.topic, score)
        for row, score in zip(sample.itertuples(), SIMULATED_SCORES, strict=False)
    ]
    stats = get_online_stats([h.chunk_id for h in hits], DEFAULT_REPO_PATH)
    reranked = rerank(hits, stats)
    print("  Antes (scores simulados do Qdrant):")
    for i, h in enumerate(hits, 1):
        print(f"    {i}. {h.score:.4f}  {h.source}")
    print("  Depois do rerank:")
    for i, h in enumerate(reranked, 1):
        print(f"    {i}. {h.score:.4f}  {h.source}")


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # accents on any terminal locale
    if not DEFAULT_CHUNKS_PATH.exists():
        print(f"Arquivo {DEFAULT_CHUNKS_PATH.as_posix()} não encontrado. Rode `make etapa-01`.")
        return 1
    chunks = pd.read_parquet(DEFAULT_CHUNKS_PATH)
    show_definitions()
    run_materialize()
    show_online(chunks)
    show_rerank(chunks)
    return 0


if __name__ == "__main__":
    sys.exit(main())
