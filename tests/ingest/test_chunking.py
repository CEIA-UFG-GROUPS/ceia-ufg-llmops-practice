from datetime import date

from llmops_recap.ingest.chunking import chunk_markdown

UPDATED = date(2026, 1, 1)


def test_chunks_respect_max_chars_and_ids_are_stable():
    text = "# A\n" + "x" * 4000 + "\n## B\nshort but long enough " * 5
    a = chunk_markdown(text, source="mlflow/a.md", topic="experiment-tracking", updated_at=UPDATED)
    b = chunk_markdown(text, source="mlflow/a.md", topic="experiment-tracking", updated_at=UPDATED)
    assert all(len(c.text) <= 1500 for c in a)
    assert [c.chunk_id for c in a] == [c.chunk_id for c in b]


def test_chunk_ids_are_16_hex_and_unique():
    text = "# A\n" + "word " * 1000
    chunks = chunk_markdown(text, source="dvc/start.md", topic="dvc", updated_at=UPDATED)
    assert len(chunks) > 1
    ids = [c.chunk_id for c in chunks]
    assert len(set(ids)) == len(ids)
    assert all(len(i) == 16 and int(i, 16) >= 0 for i in ids)


def test_splits_on_headings_first():
    section_a = "# Tracking\n" + "MLflow logs params and metrics for every run. " * 5
    section_b = "## Registry\n" + "The registry stores model versions with aliases. " * 5
    chunks = chunk_markdown(
        section_a + "\n" + section_b,
        source="mlflow/x.md",
        topic="model-registry",
        updated_at=UPDATED,
    )
    assert len(chunks) == 2
    assert chunks[0].text.startswith("# Tracking")
    assert chunks[1].text.startswith("## Registry")


def test_hash_lines_inside_code_fences_are_not_headings():
    text = (
        "# Setup\nInstall the tool and configure the remote storage properly.\n"
        "```bash\n# this is a shell comment, not a heading\ndvc push\n```\n"
        "More explanation after the code block, long enough to matter."
    )
    chunks = chunk_markdown(text, source="dvc/setup.md", topic="dvc", updated_at=UPDATED)
    assert len(chunks) == 1
    assert "dvc push" in chunks[0].text


def test_long_section_uses_overlapping_windows():
    words = " ".join(f"w{i}" for i in range(800))
    chunks = chunk_markdown(
        "# Long\n" + words,
        source="a.md",
        topic="dvc",
        updated_at=UPDATED,
        max_chars=500,
        overlap=100,
    )
    assert len(chunks) > 2
    assert all(len(c.text) <= 500 for c in chunks)
    # Consecutive windows share some text (overlap).
    first_tail = chunks[0].text.split()[-1]
    assert first_tail in chunks[1].text


def test_tiny_heading_only_sections_are_merged_not_dropped():
    text = "# Title\n## Subtitle\n" + "Real content sentence about feature views. " * 3
    chunks = chunk_markdown(text, source="feast/a.md", topic="feature-store", updated_at=UPDATED)
    assert len(chunks) == 1
    assert "# Title" in chunks[0].text and "Real content" in chunks[0].text


def test_metadata_is_propagated():
    text = "# Olá\n" + "Conteúdo em português sobre Kubernetes e pods. " * 3
    [chunk] = chunk_markdown(
        text, source="kubernetes/overview.pt.md", topic="kubernetes", lang="pt", updated_at=UPDATED
    )
    assert chunk.source == "kubernetes/overview.pt.md"
    assert chunk.topic == "kubernetes"
    assert chunk.lang == "pt"
    assert chunk.updated_at == UPDATED
