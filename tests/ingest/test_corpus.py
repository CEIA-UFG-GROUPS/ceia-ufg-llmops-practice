import json
from datetime import date

from llmops_recap.ingest.chunking import Chunk
from llmops_recap.ingest.corpus import clean_markdown, load_corpus


def write_version(root, version="v1"):
    vdir = root / version
    (vdir / "dvc").mkdir(parents=True)
    (vdir / "kubernetes").mkdir()
    (vdir / "dvc" / "start.md").write_text(
        "---\ntitle: Get Started\n---\n# Get Started\n"
        + "DVC versions data next to your Git repository. " * 4,
        encoding="utf-8",
    )
    (vdir / "kubernetes" / "overview.pt.md").write_text(
        "# Visão geral\n" + "O Kubernetes orquestra contêineres em clusters. " * 4,
        encoding="utf-8",
    )
    manifest = {"dvc/start.md": "dvc", "kubernetes/overview.pt.md": "kubernetes"}
    (vdir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    sources = {
        "dvc/start.md": {"updated_at": "2025-05-01"},
        "kubernetes/overview.pt.md": {"updated_at": "2024-02-03", "lang": "pt"},
    }
    (vdir / "sources.json").write_text(json.dumps(sources), encoding="utf-8")


def test_load_corpus_reads_manifest_topics_and_metadata(tmp_path):
    write_version(tmp_path)
    df = load_corpus("v1", root=tmp_path)
    assert list(df.columns) == list(Chunk.__dataclass_fields__)
    assert set(df["topic"]) == {"dvc", "kubernetes"}
    pt = df[df["source"] == "kubernetes/overview.pt.md"].iloc[0]
    assert pt["lang"] == "pt"
    assert pt["updated_at"] == date(2024, 2, 3)
    en = df[df["source"] == "dvc/start.md"].iloc[0]
    assert en["lang"] == "en"
    assert "title: Get Started" not in en["text"]


def test_load_corpus_without_sources_defaults_lang_from_suffix(tmp_path):
    write_version(tmp_path)
    (tmp_path / "v1" / "sources.json").unlink()
    df = load_corpus("v1", root=tmp_path)
    langs = dict(zip(df["source"], df["lang"], strict=False))
    assert langs["kubernetes/overview.pt.md"] == "pt"
    assert langs["dvc/start.md"] == "en"


def test_clean_markdown_strips_front_matter_imports_comments_and_shortcodes():
    raw = (
        "---\ntitle: X\n---\n"
        "import Tabs from '@theme/Tabs';\n"
        "<!-- hidden -->\n"
        'A {{< glossary_tooltip text="Pod" term_id="pod" >}} runs {{< note >}}here.\n'
    )
    out = clean_markdown(raw)
    assert "title: X" not in out
    assert "import Tabs" not in out
    assert "hidden" not in out
    assert "A Pod runs here." in out
