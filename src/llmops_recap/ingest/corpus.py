"""Load a versioned raw corpus (`data/corpus/raw/{v1,v2}`) into a DataFrame of chunks.

Each version directory holds the markdown files plus:
- `manifest.json`: `{relative_path: topic}` (which files belong to the corpus);
- `sources.json` (optional): `{relative_path: {"updated_at": "YYYY-MM-DD", "lang": "en"|"pt", ...}}`
  with provenance written by `scripts/build_corpus.py`.

Usage: python -m llmops_recap.ingest.corpus --version v1 --out data/corpus/chunks.parquet
"""

import argparse
import json
import re
from dataclasses import asdict, fields
from datetime import date
from pathlib import Path
from typing import Literal

import pandas as pd

from llmops_recap.ingest.chunking import Chunk, chunk_markdown

DEFAULT_ROOT = Path("data/corpus/raw")
COLUMNS = [f.name for f in fields(Chunk)]
# Used when `sources.json` has no date for a file (keeps loading deterministic).
FALLBACK_DATE = date(1970, 1, 1)

_FRONT_MATTER = re.compile(r"\A---\r?\n.*?\r?\n---\r?\n", re.DOTALL)
_MDX_IMPORT_EXPORT = re.compile(r"^(import|export)\s.*$", re.MULTILINE)
_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_SHORTCODE_WITH_TEXT = re.compile(r"\{\{[<%][^}]*?\btext=\"([^\"]*)\"[^}]*?[>%]\}\}")
_SHORTCODE = re.compile(r"\{\{[<%].*?[>%]\}\}")
_BLANK_LINES = re.compile(r"\n{3,}")


def clean_markdown(text: str) -> str:
    """Remove markup that is noise for retrieval: front matter, MDX imports, comments,
    Hugo shortcodes (keeping their visible `text="..."`)."""
    text = _FRONT_MATTER.sub("", text)
    text = _MDX_IMPORT_EXPORT.sub("", text)
    text = _HTML_COMMENT.sub("", text)
    text = _SHORTCODE_WITH_TEXT.sub(r"\1", text)
    text = _SHORTCODE.sub("", text)
    return _BLANK_LINES.sub("\n\n", text).strip()


def _lang_from_name(rel_path: str) -> Literal["en", "pt"]:
    return "pt" if rel_path.endswith((".pt.md", ".pt.mdx")) else "en"


def load_corpus(version: Literal["v1", "v2"], root: Path = DEFAULT_ROOT) -> pd.DataFrame:
    """Chunk every file listed in `{root}/{version}/manifest.json`."""
    vdir = Path(root) / version
    manifest: dict[str, str] = json.loads((vdir / "manifest.json").read_text(encoding="utf-8"))
    sources_path = vdir / "sources.json"
    sources: dict[str, dict] = (
        json.loads(sources_path.read_text(encoding="utf-8")) if sources_path.exists() else {}
    )

    chunks: list[Chunk] = []
    for rel_path, topic in sorted(manifest.items()):
        meta = sources.get(rel_path, {})
        updated = meta.get("updated_at")
        text = clean_markdown((vdir / rel_path).read_text(encoding="utf-8"))
        chunks.extend(
            chunk_markdown(
                text,
                source=rel_path,
                topic=topic,
                lang=meta.get("lang", _lang_from_name(rel_path)),
                updated_at=date.fromisoformat(updated) if updated else FALLBACK_DATE,
            )
        )
    return pd.DataFrame([asdict(c) for c in chunks], columns=COLUMNS)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Chunk a corpus version into a parquet file.")
    parser.add_argument("--version", choices=["v1", "v2"], default="v1")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--out", type=Path, default=Path("data/corpus/chunks.parquet"))
    args = parser.parse_args(argv)

    df = load_corpus(args.version, root=args.root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)
    print(f"{len(df)} chunks from {df['source'].nunique()} files ({args.version}) -> {args.out}")


if __name__ == "__main__":
    main()
