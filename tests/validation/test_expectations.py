from datetime import date

import pandas as pd
import pytest

from llmops_recap.validation.expectations import ValidationResult, main, validate_chunks


def make_df(rows: list[dict]) -> pd.DataFrame:
    """Build a chunks DataFrame; each row overrides the fields of a valid default chunk."""
    records = []
    for i, overrides in enumerate(rows):
        row = {
            "chunk_id": f"{i:016x}",
            "text": "MLflow tracks parameters, metrics and artifacts of each run. " * 2,
            "source": "mlflow/tracking.mdx",
            "topic": "experiment-tracking",
            "lang": "en",
            "updated_at": date(2026, 1, 1),
        }
        row.update(overrides)
        records.append(row)
    return pd.DataFrame.from_records(records)


@pytest.fixture(scope="module")
def good_df() -> pd.DataFrame:
    return make_df([{}, {"topic": "dvc", "lang": "pt"}, {"topic": "serving"}])


def test_validation_flags_unknown_topic_and_short_text():
    df = make_df([{"text": "tiny", "topic": "astrology"}])
    r = validate_chunks(df)
    assert isinstance(r, ValidationResult)
    assert not r.success
    assert any("topic" in f for f in r.failures) and any("text" in f for f in r.failures)


def test_validation_passes_on_good_df(good_df):
    r = validate_chunks(good_df)
    assert r.success, r.failures
    assert r.failures == []


def test_validation_flags_duplicate_and_null_ids():
    df = make_df([{"chunk_id": "a" * 16}, {"chunk_id": "a" * 16}, {"chunk_id": None}])
    r = validate_chunks(df)
    assert not r.success
    assert r.failures and all("chunk_id" in f for f in r.failures)


def test_validation_flags_unknown_lang_and_too_long_text():
    df = make_df([{"lang": "es"}, {"text": "y" * 2001}])
    r = validate_chunks(df)
    assert not r.success
    assert any("lang" in f for f in r.failures) and any("text" in f for f in r.failures)


def test_cli_passes_on_good_parquet_and_fails_on_bad(tmp_path, capsys, good_df):
    good = tmp_path / "good.parquet"
    good_df.to_parquet(good, index=False)
    main(["--chunks", str(good)])
    assert "Resultado: APROVADO" in capsys.readouterr().out

    bad = tmp_path / "bad.parquet"
    make_df([{"topic": "astrology"}]).to_parquet(bad, index=False)
    with pytest.raises(SystemExit) as exc:
        main(["--chunks", str(bad)])
    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert "Resultado: REPROVADO" in out and "topic" in out
