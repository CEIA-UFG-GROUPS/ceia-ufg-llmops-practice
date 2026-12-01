import json

import pytest

from llmops_recap.config import Settings
from llmops_recap.evaluation import evaluate
from llmops_recap.evaluation.evaluate import (
    EvalResult,
    has_judge,
    hit_at_k,
    is_refusal,
    retrieval_only_answer_fn,
    run_evaluation,
)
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


OUT_OF_SCOPE = [
    {"question": "q3", "expected_sources": [], "topic": None, "lang": "en", "out_of_scope": True},
    {"question": "q4", "expected_sources": [], "topic": None, "lang": "pt", "out_of_scope": True},
]


@pytest.fixture
def golden_with_oos(tmp_path):
    path = tmp_path / "golden_oos.jsonl"
    rows = GOLDEN + OUT_OF_SCOPE
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return path


@pytest.fixture
def answer_fn_with_oos(fake_answer_fn):
    """q3 is refused, q4 is answered anyway; both retrieve nothing relevant."""
    answers = {
        "q3": "I don't know based on the available documentation.",
        "q4": "Use spark.executor.memory=4g.",
    }

    def answer(question: str) -> dict:
        if question in answers:
            return {"answer": answers[question], "hits": [{"source": "x.md", "text": "t"}]}
        return fake_answer_fn(question)

    return answer


def test_hit_at_k_ignores_out_of_scope_items(
    tmp_mlflow, answer_fn_with_oos, golden_with_oos, tmp_path
):
    r = run_evaluation(
        "v1",
        answer_fn=answer_fn_with_oos,
        settings=Settings(openai_api_key=None),
        golden_path=golden_with_oos,
        reports_dir=tmp_path / "reports",
    )
    assert r.n == 4
    assert r.hit_at_k == 0.5  # only q1/q2 count; q3/q4 have no expected sources
    assert r.refusal_accuracy == 0.5  # heuristic: q3 refused, q4 answered
    assert r == EvalResult("v1", 4, 0.5, None, None, True, 0.5)
    saved = json.loads((tmp_path / "reports" / "metrics_v1.json").read_text(encoding="utf-8"))
    assert saved["refusal_accuracy"] == 0.5 and saved["n_out_of_scope"] == 2


def test_refusal_accuracy_none_without_out_of_scope_items(
    tmp_mlflow, fake_answer_fn, golden_small, tmp_path
):
    r = run_evaluation(
        "v1",
        answer_fn=fake_answer_fn,
        settings=Settings(openai_api_key=None),
        golden_path=golden_small,
        reports_dir=tmp_path,
    )
    assert r.refusal_accuracy is None


def test_refusal_accuracy_uses_judge_flag_and_logs_to_mlflow(
    tmp_mlflow, answer_fn_with_oos, golden_with_oos, tmp_path, monkeypatch
):
    import mlflow

    # The judge overrides the heuristic: it flags q4 as a refusal and q3 as not.
    def fake_judge(q, c, a, s, client=None):
        return JudgeScore(4, 5, refused={"q3": False, "q4": True}.get(q))

    monkeypatch.setattr(evaluate, "judge_answer", fake_judge)
    r = run_evaluation(
        "v2",
        answer_fn=answer_fn_with_oos,
        settings=Settings(openai_api_key="k"),
        golden_path=golden_with_oos,
        reports_dir=tmp_path,
    )
    assert r.refusal_accuracy == 0.5 and r.faithfulness == 4.0
    client = mlflow.MlflowClient()
    exp = client.get_experiment_by_name(evaluate.EVAL_EXPERIMENT)
    (run,) = client.search_runs([exp.experiment_id])
    assert run.data.metrics["refusal_accuracy"] == 0.5


def test_refusal_falls_back_to_heuristic_when_judge_omits_flag(
    tmp_mlflow, answer_fn_with_oos, golden_with_oos, tmp_path, monkeypatch
):
    monkeypatch.setattr(evaluate, "judge_answer", lambda q, c, a, s, client=None: JudgeScore(3, 3))
    r = run_evaluation(
        "v1",
        answer_fn=answer_fn_with_oos,
        settings=Settings(openai_api_key="k"),
        golden_path=golden_with_oos,
        reports_dir=tmp_path,
    )
    assert r.refusal_accuracy == 0.5


@pytest.mark.parametrize(
    "answer",
    [
        "Não sei com base na documentação disponível.",
        "Nao sei.",
        "I don't know based on the available documentation.",
        "I don’t know.",
        "The provided context does not mention Terraform.",
        "O contexto não traz informações sobre o Airflow.",
    ],
)
def test_is_refusal_detects_pt_and_en_phrases(answer):
    assert is_refusal(answer)


@pytest.mark.parametrize(
    "answer",
    ["Use `dvc add data/data.xml` to track the file [1].", "Rode `evidently ui` na porta 8000."],
)
def test_is_refusal_ignores_regular_answers(answer):
    assert not is_refusal(answer)


def test_retrieval_only_answers_count_for_hit_at_k_only(
    tmp_mlflow, answer_fn_with_oos, golden_with_oos, tmp_path
):
    """No LLM (fork without secrets): answer=None -> hit@k only, no refusal metric."""

    def retrieval_only(question: str) -> dict:
        return {**answer_fn_with_oos(question), "answer": None}

    r = run_evaluation(
        "v1",
        answer_fn=retrieval_only,
        settings=Settings(openai_api_key=None),
        golden_path=golden_with_oos,
        reports_dir=tmp_path / "reports",
    )
    assert r == EvalResult("v1", 4, 0.5, None, None, True, None)
    saved = json.loads((tmp_path / "reports" / "metrics_v1.json").read_text(encoding="utf-8"))
    assert saved["provider"] == "openai" and saved["model"] == "gpt-4.1-mini"
    assert saved["refusal_accuracy"] is None and saved["judge_skipped"] is True


def test_retrieval_only_answer_fn_never_calls_the_llm():
    class FakePipeline:
        def classify(self, question):
            return "dvc", 0.9

        def retrieve(self, question, topic, proba):
            return [{"source": f"{topic}/{question}.md", "text": "t"}]

        def answer(self, question):  # pragma: no cover - must not be called
            raise AssertionError("LLM called")

    out = retrieval_only_answer_fn(FakePipeline())("q")
    assert out == {"answer": None, "hits": [{"source": "dvc/q.md", "text": "t"}]}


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


@pytest.mark.parametrize(
    ("reply", "refused"),
    [
        ('{"faithfulness": 5, "relevance": 1, "refused": true}', True),
        ('{"faithfulness": 5, "relevance": 5, "refused": false}', False),
        ('{"faithfulness": 5, "relevance": 1, "refused": "true"}', True),
        ('{"faithfulness": 5, "relevance": 1, "refused": 1}', True),
        ("faithfulness: 5, relevance: 1, refused: yes", True),
        ('{"faithfulness": 5, "relevance": 5}', None),
        ('{"faithfulness": 5, "relevance": 5, "refused": "maybe"}', None),
    ],
)
def test_judge_parses_refused_flag(fake_client_returning, reply, refused):
    fc = fake_client_returning(reply)
    score = judge_answer("q", "c", "a", Settings(llm_provider="vllm"), client=fc)
    assert score.refused is refused


def test_judge_rejects_unparseable_reply(fake_client_returning):
    with pytest.raises(ValueError):
        judge_answer(
            "q",
            "c",
            "a",
            Settings(llm_provider="vllm"),
            client=fake_client_returning("no scores here"),
        )
