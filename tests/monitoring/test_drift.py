import json
import random

import pytest

from llmops_recap.monitoring.drift import DriftSummary, build_drift_report

TOPICS = ["dvc", "mlflow", "prefect", "kubernetes"]


def entry(tag: str, rng: random.Random, *, score_mu: float, topics=TOPICS, **over) -> dict:
    e = {
        "ts": "2026-11-30T12:00:00+00:00",
        "variant": rng.choice(["v1", "v2"]),
        "is_shadow": False,
        "question_len": rng.randint(25, 70),
        "topic": rng.choice(topics),
        "topic_proba": round(rng.uniform(0.5, 0.95), 3),
        "top_score": round(rng.gauss(score_mu, 0.04), 4),
        "latency_ms": round(rng.gauss(900, 80), 1),
        "status": 200,
        "traffic_tag": tag,
        "error": None,
    }
    e.update(over)
    return e


def write_log(path, entries) -> None:
    path.write_text("".join(json.dumps(e) + "\n" for e in entries), encoding="utf-8")


def test_detects_drift_on_shifted_scores(tmp_path):
    rng = random.Random(0)
    log = tmp_path / "requests.jsonl"
    write_log(
        log,
        [entry("reference", rng, score_mu=0.8) for _ in range(60)]
        + [entry("current", rng, score_mu=0.3) for _ in range(60)],
    )
    summary = build_drift_report(log, tmp_path / "drift.html")
    assert isinstance(summary, DriftSummary)
    assert summary.drift_detected
    assert "top_score" in summary.drifted_columns
    assert summary.report_path.exists()
    assert "<html" in summary.report_path.read_text(encoding="utf-8").lower()


def test_no_drift_on_same_distribution(tmp_path):
    rng = random.Random(1)
    log = tmp_path / "requests.jsonl"
    # Same topic mix in both windows: Evidently's chi-square is a goodness-of-fit test
    # against the reference proportions, so random topic sampling alone can flag drift.
    write_log(
        log,
        [entry("reference", rng, score_mu=0.8, topic=TOPICS[i % 4]) for i in range(80)]
        + [entry("current", rng, score_mu=0.8, topic=TOPICS[i % 4]) for i in range(80)],
    )
    summary = build_drift_report(log, tmp_path / "drift.html")
    assert not summary.drift_detected
    assert summary.drifted_columns == []


def test_topic_shift_and_missing_topic_count_as_drift(tmp_path):
    rng = random.Random(2)
    log = tmp_path / "requests.jsonl"
    write_log(
        log,
        [entry("reference", rng, score_mu=0.8) for _ in range(60)]
        + [entry("current", rng, score_mu=0.8, topic=None) for _ in range(60)],
    )
    summary = build_drift_report(log, tmp_path / "drift.html")
    assert "topic" in summary.drifted_columns


def test_ignores_shadow_and_failed_requests(tmp_path):
    rng = random.Random(3)
    log = tmp_path / "requests.jsonl"
    same = [entry("reference", rng, score_mu=0.8, topic=TOPICS[i % 4]) for i in range(60)] + [
        entry("current", rng, score_mu=0.8, topic=TOPICS[i % 4]) for i in range(60)
    ]
    # Shadow copies and errors with very different scores must not create drift.
    noise = [entry("current", rng, score_mu=0.1, is_shadow=True) for _ in range(60)] + [
        entry("current", rng, score_mu=0.1, status=503) for _ in range(60)
    ]
    write_log(log, same + noise)
    summary = build_drift_report(log, tmp_path / "drift.html")
    assert "top_score" not in summary.drifted_columns


def test_insufficient_data_raises_clear_error(tmp_path):
    rng = random.Random(4)
    log = tmp_path / "requests.jsonl"
    write_log(
        log,
        [entry("reference", rng, score_mu=0.8) for _ in range(30)]
        + [entry("current", rng, score_mu=0.8) for _ in range(5)]
        + [entry("current", rng, score_mu=0.8, status=503) for _ in range(20)],
    )
    with pytest.raises(ValueError, match="Dados insuficientes para a tag 'current'"):
        build_drift_report(log, tmp_path / "drift.html")
