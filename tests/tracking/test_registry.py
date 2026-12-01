import pandas as pd
import pytest

from llmops_recap.classifier.train import predict_topic, train_topic_classifier
from llmops_recap.rag.prompts import PROMPTS
from llmops_recap.tracking import registry
from llmops_recap.tracking.registry import (
    champion_version,
    load_champion_classifier,
    load_prompt,
    log_and_register_classifier,
    register_prompts,
)


@pytest.fixture(scope="module")
def model():
    rows = [
        {"question": q, "topic": t, "lang": "pt"}
        for t, words in {"dvc": "dvc push remote", "monitoring": "evidently drift report"}.items()
        for q in (f"como usar {words}?", f"o que é {words}?", f"por que {words}?")
    ]
    return train_topic_classifier(pd.DataFrame(rows))


@pytest.fixture
def png(tmp_path):
    path = tmp_path / "shap.png"
    path.write_bytes(b"\x89PNG\r\n\x1a\n")
    return path


def test_first_model_becomes_champion(tmp_mlflow, model, png):
    v1 = log_and_register_classifier(model, {"accuracy": 0.8}, png)
    assert champion_version() == v1
    loaded = load_champion_classifier()
    assert predict_topic(loaded, "dvc push remote")[0] == "dvc"


def test_champion_alias_only_moves_when_better(tmp_mlflow, model, png):
    v1 = log_and_register_classifier(model, {"accuracy": 0.8}, png)
    v2 = log_and_register_classifier(model, {"accuracy": 0.7}, png)
    assert v2 != v1
    assert champion_version() == v1
    v3 = log_and_register_classifier(model, {"accuracy": 0.8}, png)
    assert champion_version() == v3  # ties promote the newer model


def test_no_promotion_when_disabled(tmp_mlflow, model, png):
    v1 = log_and_register_classifier(model, {"accuracy": 0.5}, png)
    log_and_register_classifier(model, {"accuracy": 0.9}, png, promote_if_better=False)
    assert champion_version() == v1


def test_run_logs_metrics_params_and_shap(tmp_mlflow, model, png):
    import mlflow

    log_and_register_classifier(model, {"accuracy": 0.8, "fairness_gap": 0.1}, png)
    client = mlflow.MlflowClient()
    exp = client.get_experiment_by_name(registry.CLASSIFIER_EXPERIMENT)
    (run,) = client.search_runs([exp.experiment_id])
    assert run.data.metrics["fairness_gap"] == pytest.approx(0.1)
    assert any(k.startswith("clf__") for k in run.data.params)
    assert "shap.png" in {a.path for a in client.list_artifacts(run.info.run_id)}


def test_run_logs_accuracy_per_topic_and_best_worst_tags(tmp_mlflow, model, png):
    import mlflow

    metrics = {
        "accuracy": 0.8,
        "accuracy_by_topic": {"dvc": 1.0, "deploy-strategies": 0.6},
        "best_topic": "dvc",
        "worst_topic": "deploy-strategies",
        "fairness_gap": 0.4,
    }
    log_and_register_classifier(model, metrics, png)
    client = mlflow.MlflowClient()
    exp = client.get_experiment_by_name(registry.CLASSIFIER_EXPERIMENT)
    (run,) = client.search_runs([exp.experiment_id])
    assert run.data.metrics["accuracy_dvc"] == pytest.approx(1.0)
    assert run.data.metrics["accuracy_deploy_strategies"] == pytest.approx(0.6)
    assert run.data.metrics["fairness_gap"] == pytest.approx(0.4)
    assert run.data.tags["best_topic"] == "dvc"
    assert run.data.tags["worst_topic"] == "deploy-strategies"


def test_register_and_load_prompts(tmp_mlflow):
    versions = register_prompts({"v1": "A {context} {question}", "v2": "B {context} {question}"})
    assert set(versions) == {"v1", "v2"} and versions["v1"] != versions["v2"]
    assert load_prompt("v2") == "B {context} {question}"
    # Re-registering identical templates reuses the existing versions.
    assert register_prompts({"v1": "A {context} {question}"}) == {"v1": versions["v1"]}


def test_load_prompt_falls_back_when_mlflow_unavailable(tmp_mlflow, monkeypatch, caplog):
    def boom(*args, **kwargs):
        raise ConnectionError("mlflow down")

    monkeypatch.setattr(registry.mlflow.genai, "load_prompt", boom)
    with caplog.at_level("WARNING"):
        assert load_prompt("v1") == PROMPTS["v1"]
    assert "fallback" in caplog.text.lower()
