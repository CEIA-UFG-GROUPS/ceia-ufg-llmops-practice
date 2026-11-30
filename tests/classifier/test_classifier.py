import pandas as pd
import pytest

from llmops_recap.classifier.explain import explain_question, save_shap_summary
from llmops_recap.classifier.train import (
    evaluate_classifier,
    predict_topic,
    train_topic_classifier,
)
from llmops_recap.topics import TOPICS

# Two keyword phrases per topic; PT and EN templates turn them into 6 questions per topic.
KEYWORDS: dict[str, tuple[str, str]] = {
    "kubernetes": ("kubernetes pod", "kubectl cluster"),
    "mcp": ("mcp server", "mcp tools"),
    "data-validation": ("great expectations", "validação schema"),
    "experiment-tracking": ("mlflow run", "métricas experimento"),
    "dvc": ("dvc push", "dvc remote"),
    "pipelines": ("prefect flow", "prefect task"),
    "feature-store": ("feast feature", "feature store"),
    "model-registry": ("registry alias", "champion versão"),
    "cicd": ("github actions", "cml workflow"),
    "serving": ("vllm serving", "endpoint latência"),
    "deploy-strategies": ("canary deploy", "rollout blue-green"),
    "monitoring": ("evidently drift", "monitoramento drift"),
    "explainability": ("shap values", "explicabilidade shap"),
}

PT_TEMPLATES = ("como usar {k} no projeto?", "o que é {k}?", "qual o papel de {k}?")
EN_TEMPLATES = ("how do I use {k}?", "what is {k}?", "why use {k} here?")


@pytest.fixture(scope="module")
def train_df() -> pd.DataFrame:
    rows = []
    for topic in TOPICS:
        k1, k2 = KEYWORDS[topic]
        for i, tpl in enumerate(PT_TEMPLATES):
            q = tpl.format(k=k1 if i % 2 else k2)
            rows.append({"question": q, "topic": topic, "lang": "pt"})
        for i, tpl in enumerate(EN_TEMPLATES):
            q = tpl.format(k=k2 if i % 2 else k1)
            rows.append({"question": q, "topic": topic, "lang": "en"})
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def model(train_df):
    return train_topic_classifier(train_df)


def test_fixture_shape(train_df):
    assert len(train_df) == 13 * 6


def test_classifier_learns_keywords(model):
    assert predict_topic(model, "como versionar dados com dvc push?")[0] == "dvc"


def test_predict_topic_returns_probability(model):
    topic, proba = predict_topic(model, "canary deploy rollout")
    assert topic in TOPICS
    assert 0.0 < proba <= 1.0


def test_fairness_gap_reported(model, train_df):
    r = evaluate_classifier(model, train_df)
    assert set(r) >= {"accuracy", "accuracy_pt", "accuracy_en", "fairness_gap"}
    assert r["fairness_gap"] == pytest.approx(abs(r["accuracy_pt"] - r["accuracy_en"]))
    assert 0.0 <= r["accuracy"] <= 1.0


def test_shap_top_token_is_keyword(model):
    toks = explain_question(model, "canary deploy rollout")
    assert any(t in {"canary", "deploy", "rollout"} for t, _ in toks[:3])


def test_shap_tokens_sorted_by_contribution(model):
    toks = explain_question(model, "canary deploy rollout", top_n=5)
    assert 0 < len(toks) <= 5
    values = [v for _, v in toks]
    assert values == sorted(values, reverse=True)


def test_save_shap_summary_writes_png(model, train_df, tmp_path):
    out = save_shap_summary(model, train_df, tmp_path / "shap.png")
    assert out.exists()
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
