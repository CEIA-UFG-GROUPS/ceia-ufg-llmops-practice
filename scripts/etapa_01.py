"""Stage 01 walkthrough: DVC-versioned corpus (v1 -> v2) and Great Expectations validation.

Run with `make etapa-01` (after `dvc pull`). Output is in PT-BR for the class.
"""

import hashlib
import json
import re
import sys
from pathlib import Path

import pandas as pd

from llmops_recap.validation.expectations import build_expectations, validate_chunks

RAW = Path("data/corpus/raw")
CHUNKS = Path("data/corpus/chunks.parquet")


def title(text: str) -> None:
    print(f"\n=== {text} ===")


def dvc_pointer(path: Path) -> dict[str, str]:
    """Read md5/size/nfiles from a .dvc pointer file (tiny YAML, parsed by hand)."""
    content = path.read_text(encoding="utf-8")
    return dict(re.findall(r"^\s*-?\s*(md5|size|nfiles):\s*(\S+)", content, re.MULTILINE))


def file_hashes(version_dir: Path) -> dict[str, str]:
    return {
        p.relative_to(version_dir).as_posix(): hashlib.md5(p.read_bytes()).hexdigest()
        for p in sorted(version_dir.rglob("*"))
        if p.is_file() and p.name not in {"manifest.json", "sources.json"}
    }


def show_versions() -> None:
    title("1. Versões do corpus rastreadas pelo DVC")
    print("No git ficam só os ponteiros .dvc (hash + tamanho); os arquivos vêm do remote.")
    for version in ("v1", "v2"):
        info = dvc_pointer(RAW / f"{version}.dvc")
        print(
            f"  {version}: md5={info.get('md5')}  arquivos={info.get('nfiles')}  "
            f"bytes={info.get('size')}"
        )


def show_diff() -> None:
    title("2. O que mudou de v1 para v2 (resumo no estilo `dvc diff`)")
    v1, v2 = file_hashes(RAW / "v1"), file_hashes(RAW / "v2")
    manifest = json.loads((RAW / "v2" / "manifest.json").read_text(encoding="utf-8"))
    added = sorted(set(v2) - set(v1))
    deleted = sorted(set(v1) - set(v2))
    modified = sorted(f for f in set(v1) & set(v2) if v1[f] != v2[f])
    for label, files in (("Adicionados", added), ("Modificados", modified), ("Removidos", deleted)):
        print(f"  {label}: {len(files)}")
        for f in files:
            print(f"    - {f}  [{manifest.get(f, '?')}]")
    new_topics = sorted({manifest[f] for f in added} - {manifest[f] for f in v1 if f in manifest})
    if new_topics:
        print(f"  Tópicos novos no v2: {', '.join(new_topics)}")


def show_validation() -> bool:
    title("3. Validação dos chunks com Great Expectations")
    df = pd.read_parquet(CHUNKS)
    print(
        f"  {CHUNKS.as_posix()}: {len(df)} chunks, {df['source'].nunique()} arquivos, "
        f"{df['topic'].nunique()} tópicos"
    )
    print("  Contrato de dados (expectativas):")
    for exp in build_expectations():
        params = {
            k: getattr(exp, k)
            for k in ("column", "min_value", "max_value", "value_set")
            if getattr(exp, k, None) is not None
        }
        print(f"    - {exp.expectation_type} {params}")
    result = validate_chunks(df)
    if result.success:
        print("  Resultado: APROVADO - todas as expectativas foram atendidas.")
    else:
        print("  Resultado: REPROVADO")
        for failure in result.failures:
            print(f"    x {failure}")
    return result.success


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # accents on any terminal locale
    show_versions()
    show_diff()
    ok = show_validation()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
