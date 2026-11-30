"""MLflow tracking and registry for the topic classifier and the RAG prompts.

- Classifier: every training run is logged to the `topic-classifier` experiment
  (params, metrics, SHAP summary PNG, sklearn model) and registered as a new
  version of `topic-classifier`. The `champion` alias only moves when the new
  version's `accuracy` is >= the current champion's (or there is no champion).
- Prompts: the RAG system prompts live in the MLflow Prompt Registry under
  `rag-system`, with aliases `rag-v1`/`rag-v2` pointing at the matching
  version. (MLflow reserves `v<number>` alias names for version references,
  so the plain `v1`/`v2` cannot be used as aliases.)

The tracking URI comes from `Settings.mlflow_tracking_uri` (env
`MLFLOW_TRACKING_URI`); the registry uses the same store.
"""

import logging
import math
import re
import urllib.parse
import urllib.request
from pathlib import Path

import mlflow
import mlflow.genai
import mlflow.sklearn
import sklearn
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from sklearn.pipeline import Pipeline

from llmops_recap.config import Settings

logger = logging.getLogger(__name__)

CLASSIFIER_NAME = "topic-classifier"
CLASSIFIER_EXPERIMENT = "topic-classifier"
CHAMPION_ALIAS = "champion"
PROMPT_NAME = "rag-system"


def prompt_alias(variant: str) -> str:
    """Prompt Registry alias of a RAG variant (`v1` -> `rag-v1`)."""
    return f"rag-{variant}"


_PARAM_TYPES = (str, int, float, bool, tuple, type(None))


def _configure(settings: Settings | None) -> MlflowClient:
    """Point the global MLflow client at the configured tracking server."""
    mlflow.set_tracking_uri((settings or Settings()).mlflow_tracking_uri)
    return MlflowClient()


def _model_params(model: Pipeline) -> dict[str, str]:
    """Hyperparameters of the pipeline steps (`tfidf__ngram_range`, `clf__C`, ...)."""
    return {
        key: str(value)
        for key, value in model.get_params(deep=True).items()
        if "__" in key and isinstance(value, _PARAM_TYPES)
    }


def _metric_slug(name: str) -> str:
    """MLflow-friendly metric suffix: `deploy-strategies` -> `deploy_strategies`."""
    return re.sub(r"[^0-9A-Za-z_]", "_", name)


def _split_metrics(metrics: dict) -> tuple[dict[str, float], dict[str, str]]:
    """Numeric metrics and string tags from `evaluate_classifier`'s output.

    Nested dicts are flattened: `accuracy_by_topic={"dvc": 0.9}` becomes the
    metric `accuracy_dvc`. String values (`best_topic`, `worst_topic`) become tags.
    """
    numbers: dict[str, float] = {}
    tags: dict[str, str] = {}
    for key, value in metrics.items():
        if isinstance(value, dict):
            prefix = key.removesuffix("_by_topic")
            for sub, sub_value in value.items():
                numbers[f"{prefix}_{_metric_slug(str(sub))}"] = float(sub_value)
        elif isinstance(value, str):
            tags[key] = value
        else:
            numbers[key] = float(value)
    return numbers, tags


def champion_version(*, settings: Settings | None = None) -> str | None:
    """Version currently holding the `champion` alias, or None."""
    client = _configure(settings)
    try:
        return str(client.get_model_version_by_alias(CLASSIFIER_NAME, CHAMPION_ALIAS).version)
    except MlflowException:
        return None


def _champion_accuracy(client: MlflowClient) -> float | None:
    try:
        mv = client.get_model_version_by_alias(CLASSIFIER_NAME, CHAMPION_ALIAS)
    except MlflowException:
        return None
    acc = client.get_run(mv.run_id).data.metrics.get("accuracy") if mv.run_id else None
    return None if acc is None or math.isnan(acc) else acc


def log_and_register_classifier(
    model: Pipeline,
    metrics: dict,
    shap_png: Path,
    *,
    promote_if_better: bool = True,
    settings: Settings | None = None,
) -> str:
    """Log a training run, register the model and maybe promote it to `champion`.

    `metrics` is `evaluate_classifier`'s output: each `accuracy_by_topic` entry
    is logged as the metric `accuracy_<topic>` (slug sanitised) and
    `best_topic`/`worst_topic` as run tags.

    Returns the new registered model version. With `promote_if_better`, the
    `champion` alias moves to it when `metrics["accuracy"]` is >= the current
    champion's accuracy, or when no champion exists yet.
    """
    client = _configure(settings)
    mlflow.set_experiment(CLASSIFIER_EXPERIMENT)
    with mlflow.start_run():
        mlflow.log_params(_model_params(model))
        numbers, tags = _split_metrics(metrics)
        mlflow.log_metrics(numbers)
        if tags:
            mlflow.set_tags(tags)
        mlflow.log_artifact(str(shap_png))
        info = mlflow.sklearn.log_model(
            model,
            name="model",
            registered_model_name=CLASSIFIER_NAME,
            # Explicit requirements skip MLflow's inference, which re-imports the
            # model in a subprocess and costs minutes per call.
            pip_requirements=[f"scikit-learn=={sklearn.__version__}"],
        )
    version = str(info.registered_model_version)

    if promote_if_better:
        accuracy = metrics.get("accuracy")
        current = _champion_accuracy(client)
        if current is None or (accuracy is not None and accuracy >= current):
            client.set_registered_model_alias(CLASSIFIER_NAME, CHAMPION_ALIAS, version)
            logger.info("Version %s of %s is the new champion", version, CLASSIFIER_NAME)
        else:
            logger.info(
                "Version %s not promoted: accuracy %s < champion %s", version, accuracy, current
            )
    return version


def load_champion_classifier(*, settings: Settings | None = None) -> Pipeline:
    """Load the sklearn pipeline behind `models:/topic-classifier@champion`."""
    _configure(settings)
    return mlflow.sklearn.load_model(f"models:/{CLASSIFIER_NAME}@{CHAMPION_ALIAS}")


def _check_server(uri: str, timeout: float = 2.0) -> None:
    """Raise if an HTTP tracking server does not answer `/health` (no-op for local stores)."""
    if urllib.parse.urlparse(uri).scheme not in {"http", "https"}:
        return
    with urllib.request.urlopen(f"{uri.rstrip('/')}/health", timeout=timeout):
        pass


def _load_prompt_version(variant: str):
    # cache_ttl_seconds=0: aliases move, always read the current target.
    return mlflow.genai.load_prompt(
        f"prompts:/{PROMPT_NAME}@{prompt_alias(variant)}",
        link_to_model=False,
        cache_ttl_seconds=0,
    )


def register_prompts(
    prompts: dict[str, str], *, settings: Settings | None = None
) -> dict[str, int]:
    """Register each `{variant: template}` in the Prompt Registry, aliased `rag-<variant>`.

    A variant whose alias already points at an identical template is not
    registered again. Returns `{variant: version}`.
    """
    _configure(settings)
    versions: dict[str, int] = {}
    for variant, template in prompts.items():
        try:
            current = _load_prompt_version(variant)
        except MlflowException:
            current = None
        if current is not None and current.template == template:
            versions[variant] = int(current.version)
            continue
        pv = mlflow.genai.register_prompt(
            name=PROMPT_NAME,
            template=template,
            commit_message=f"RAG system prompt {variant}",
            tags={"variant": variant},
        )
        mlflow.genai.set_prompt_alias(
            PROMPT_NAME, alias=prompt_alias(variant), version=int(pv.version)
        )
        versions[variant] = int(pv.version)
    return versions


def load_prompt(variant: str, *, settings: Settings | None = None) -> str:
    """Prompt template for `variant` from the Prompt Registry.

    Falls back to `rag.prompts.PROMPTS[variant]` (with a warning) when MLflow is
    unreachable or the prompt was never registered, so the RAG keeps working.
    """
    uri = (settings or Settings()).mlflow_tracking_uri
    try:
        # Fail fast: the MLflow HTTP client retries with backoff for minutes.
        _check_server(uri)
        _configure(settings)
        return _load_prompt_version(variant).template
    except Exception as exc:  # noqa: BLE001 - any MLflow failure means "use the fallback"
        from llmops_recap.rag.prompts import PROMPTS

        logger.warning(
            "Prompt '%s@%s' unavailable in MLflow (%s); using local fallback rag.prompts",
            PROMPT_NAME,
            prompt_alias(variant),
            exc,
        )
        return PROMPTS[variant]
