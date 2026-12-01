import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "check_docs_links", ROOT / "scripts" / "check_docs_links.py"
)
checker = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(checker)


def test_repo_docs_cite_only_existing_paths():
    docs = checker.doc_files()
    assert any(p.name == "README.md" for p in docs)
    assert any(p.parent.name == "etapas" for p in docs)
    missing = checker.check_repo()
    assert not missing, "\n".join(str(m) for m in missing)


def test_every_stage_target_points_at_its_guide():
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    for n in range(12):
        recipe = makefile.split(f"\netapa-{n:02d}:\n", 1)[1].split("\n\n", 1)[0]
        guide = recipe.rsplit("📖 ", 1)[1].split('"', 1)[0]
        assert guide.startswith(f"docs/etapas/{n:02d}-"), guide
        assert (ROOT / guide).is_file(), guide


def test_rules_on_a_fake_repo(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("", encoding="utf-8")
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "big.parquet.dvc").write_text("", encoding="utf-8")
    (tmp_path / "data" / "raw.dvc").write_text("", encoding="utf-8")
    (tmp_path / "docs").mkdir()
    doc = tmp_path / "docs" / "guide.md"
    doc.write_text(
        "\n".join(
            [
                "ok: `src/app.py`, `src/app.py:12`, [app](../src/app.py#L3), `data/big.parquet`",
                "dvc dir: `data/raw/v1/file.md`",
                "ignored: `make etapa-01`, `BAAI/bge-m3`, `http://localhost:8000`,",
                "`reports/drift.html`, `runtime/logs/x.jsonl`, `src/*.py`, `/app/data`",
                "`models:/topic-classifier@champion`, [site](https://example.com), [a](#x)",
                "```",
                "src/missing_in_fence.py `src/missing_in_fence.py`",
                "```",
                "bad: `src/nope.py` and [nope](../src/nope.md) and `missing.yaml`",
            ]
        ),
        encoding="utf-8",
    )
    missing = checker.check_file(doc, tmp_path)
    assert [(m.line, m.target) for m in missing] == [
        (9, "../src/nope.md"),
        (9, "src/nope.py"),
        (9, "missing.yaml"),
    ]
