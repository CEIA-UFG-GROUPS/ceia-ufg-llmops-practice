import json

import pytest

from llmops_recap.config import Settings
from llmops_recap.evaluation import evaluate
from llmops_recap.evaluation.evaluate import EvalResult, has_judge, hit_at_k, run_evaluation
from llmops_recap.evaluation.judge import JudgeScore, judge_answer

GOLDEN = [
    {"question": "q1", "expected_sources": ["dvc/get-started.md"], "topic": "dvc", "lang": "en"},
    {
        "question": "q2",
        "expected_sources": ["shap/readme.md"],
        "topic": "explainability",
        "lang": "pt",
    },
]


@pytest.fixture
def golden_small(tmp_path):
    path = tmp_path / "golden.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in GOLDEN), encoding="utf-8")
    return path


@pytest.fixture
def fake_answer_fn():
    """q1 retrieves the expected source at rank 2; q2 misses it entirely."""

    def answer(question: str) -> dict:
        sources = {
            "q1": ["mlflow/tracking.mdx", "dvc/get-started.md"],
            "q2": ["dvc/get-started.md"],
        }[question]
        return {
            "answer": f"answer to {question}",
            "hits": [{"source": s, "text": f"text of {s}"} for s in sources],
        }

    return answer


def test_hit_at_k_counts_expected_source_in_top_k():
    hits = [{"source": "a"}, {"source": "b"}]
    assert hit_at_k(hits, ["b"], k=2) is True
    assert hit_at_k(hits, ["b"], k=1) is False


def test_eval_without_key_skips_judge(tmp_mlflow, fake_answer_fn, golden_small, tmp_path):
    r = run_evaluation(
        "v1",
        answer_fn=fake_answer_fn,
        settings=Settings(openai_api_key=None),
        golden_path=golden_small,
        reports_dir=tmp_path / "reports",
    )
    assert r.judge_skipped and r.faithfulness is None and 0 <= r.hit_at_k <= 1
    assert r == EvalResult("v1", 2, 0.5, None, None, True)
    saved = json.loads((tmp_path / "reports" / "metrics_v1.json").read_text(encoding="utf-8"))
    assert saved["hit_at_k"] == 0.5 and saved["judge_skipped"] is True


def test_eval_logs_params_and_metrics_to_mlflow(tmp_mlflow, fake_answer_fn, golden_small, tmp_path):
    import mlflow

    run_evaluation(
        "v2",
        answer_fn=fake_answer_fn,
        settings=Settings(llm_provider="gemini"),
        golden_path=golden_small,
        k=1,
        reports_dir=tmp_path,
    )
    client = mlflow.MlflowClient()
    exp = client.get_experiment_by_name(evaluate.EVAL_EXPERIMENT)
    (run,) = client.search_runs([exp.experiment_id])
    assert run.data.params["variant"] == "v2"
    assert run.data.params["provider"] == "gemini"
    assert run.data.params["model"] == "gemini-2.5-flash"
    assert len(run.data.params["prompt_sha"]) == 12
    assert run.data.metrics["hit_at_k"] == 0.0  # q1's source is only at rank 2


def test_eval_with_judge_averages_scores(
    tmp_mlflow, fake_answer_fn, golden_small, tmp_path, monkeypatch
):
    monkeypatch.setattr(evaluate, "judge_answer", lambda q, c, a, s, client=None: JudgeScore(4, 5))
    r = run_evaluation(
        "v1",
        answer_fn=fake_answer_fn,
        settings=Settings(openai_api_key="k"),
        golden_path=golden_small,
        reports_dir=tmp_path,
    )
    assert not r.judge_skipped and r.faithfulness == 4.0 and r.relevance == 5.0


def test_has_judge_depends_on_provider_key():
    assert not has_judge(Settings(llm_provider="openai"))
    assert has_judge(Settings(llm_provider="openai", openai_api_key="k"))
    assert not has_judge(Settings(llm_provider="gemini", openai_api_key="k"))
    assert has_judge(Settings(llm_provider="vllm"))  # local server: no key needed


def test_judge_parses_and_clamps(fake_client_returning):
    fc = fake_client_returning('{"faithfulness": 9, "relevance": "4"}')
    s = Settings(llm_provider="vllm")
    assert judge_answer("q", "c", "a", s, client=fc) == JudgeScore(5, 4)


def test_judge_tolerates_fenced_json_and_low_values(fake_client_returning):
    fc = fake_client_returning('Here:\n```json\n{"faithfulness": 0, "relevance": 3.6}\n```')
    assert judge_answer("q", "c", "a", Settings(llm_provider="vllm"), client=fc) == JudgeScore(1, 4)


def test_judge_rejects_unparseable_reply(fake_client_returning):
    with pytest.raises(ValueError):
        judge_answer(
            "q",
            "c",
            "a",
            Settings(llm_provider="vllm"),
            client=fake_client_returning("no scores here"),
        )
