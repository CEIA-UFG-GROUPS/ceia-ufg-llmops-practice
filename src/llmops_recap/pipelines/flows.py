"""Prefect flows: corpus indexing, topic classifier training and RAG evaluation.

Each step is a Prefect task with a PT-BR name, so the Prefect UI
(http://localhost:4200) shows the pipeline as it is taught in class, and every
task logs what it is doing through `get_run_logger()`.

- `indexing_flow`: load + chunk the corpus -> validate the chunks (Great
  Expectations; any failure raises `ValueError` and the flow ends FAILED) ->
  per-chunk features in Feast -> embeddings (pre-computed for v1, BGE-M3 for v2)
  -> Qdrant collection.
- `training_flow`: stratified 80/20 split -> train -> evaluate (accuracy and
  fairness gap) -> SHAP summary -> register the RAG prompts and the classifier in
  MLflow (the `champion` alias moves only if the new model is at least as good).
- `evaluation_flow`: hit@k (+ LLM-as-judge when there is a key) of a RAG variant
  on the golden set, logged to the MLflow experiment `rag-eval`.

Qdrant and MLflow come from `Settings` (service URLs). Without Docker, use
`--qdrant memory` (pre-computed embeddings in an in-memory Qdrant) and
`--mlflow-uri sqlite:///runtime/mlflow.db`.

CLI:
  python -m llmops_recap.pipelines.flows index    [--version v1|v2] [--recompute] [--qdrant memory]
  python -m llmops_recap.pipelines.flows train    [--mlflow-uri URI]
  python -m llmops_recap.pipelines.flows evaluate [--variant v1|v2] [--qdrant memory]
                                                  [--mlflow-uri URI]
"""

import argparse
import json
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from prefect import flow, get_run_logger, task
from prefect.cache_policies import NO_CACHE
from qdrant_client import QdrantClient
from sklearn.model_selection import train_test_split

from llmops_recap.classifier.explain import save_shap_summary
from llmops_recap.classifier.train import (
    DEFAULT_DATA_PATH,
    RANDOM_STATE,
    evaluate_classifier,
    load_topic_data,
    train_topic_classifier,
)
from llmops_recap.config import Settings
from llmops_recap.evaluation.evaluate import (
    DEFAULT_GOLDEN_PATH,
    EvalResult,
    build_eval_pipeline,
    run_evaluation,
)
from llmops_recap.features.store import DEFAULT_REPO_PATH, materialize
from llmops_recap.index.embeddings import BgeM3Embedder, Embedder
from llmops_recap.index.store import DEFAULT_EMBEDDINGS_PATH, build_index, load_embeddings
from llmops_recap.ingest.corpus import DEFAULT_ROOT, load_corpus
from llmops_recap.rag.prompts import PROMPTS
from llmops_recap.tracking.registry import (
    CLASSIFIER_NAME,
    PROMPT_NAME,
    champion_version,
    check_server,
    log_and_register_classifier,
    prompt_alias,
    register_prompts,
)
from llmops_recap.validation.expectations import validate_chunks

QdrantMode = Literal["server", "memory"]


def _settings(mlflow_uri: str | None = None) -> Settings:
    """`Settings` from the environment, optionally pointing MLflow elsewhere."""
    settings = Settings()
    if mlflow_uri:
        settings = settings.model_copy(update={"mlflow_tracking_uri": mlflow_uri})
    return settings


def _qdrant_client(settings: Settings, qdrant: QdrantMode) -> QdrantClient:
    if qdrant == "memory":
        return QdrantClient(":memory:")
    return QdrantClient(url=settings.qdrant_url)


def _make_embedder(settings: Settings) -> Embedder:
    return BgeM3Embedder(settings)


# --------------------------------------------------------------------------- indexing


@task(name="carregar e fatiar o corpus", cache_policy=NO_CACHE)
def load_chunks_task(corpus_version: str, root: str) -> pd.DataFrame:
    logger = get_run_logger()
    logger.info(
        "Lendo os arquivos do manifest de %s/%s e fatiando em chunks (por título, "
        "depois janelas de até 1500 caracteres com sobreposição).",
        root,
        corpus_version,
    )
    df = load_corpus(corpus_version, root=Path(root))
    logger.info(
        "%d chunks de %d arquivos, %d tópicos.",
        len(df),
        df["source"].nunique(),
        df["topic"].nunique(),
    )
    return df


@task(name="validar chunks (Great Expectations)", cache_policy=NO_CACHE)
def validate_chunks_task(df: pd.DataFrame) -> None:
    logger = get_run_logger()
    logger.info(
        "Checando o contrato de dados: chunk_id não nulo e único, texto entre 50 e 2000 "
        "caracteres, tópico entre os 13 conhecidos, idioma en/pt."
    )
    result = validate_chunks(df)
    if not result.success:
        for failure in result.failures:
            logger.error("Expectativa falhou: %s", failure)
        raise ValueError(
            f"{len(result.failures)} expectativa(s) falharam nos chunks: "
            + "; ".join(result.failures)
        )
    logger.info("Todas as expectativas passaram: os chunks podem seguir para o índice.")


@task(name="calcular features e materializar (Feast)", cache_policy=NO_CACHE)
def materialize_features_task(df: pd.DataFrame, repo_path: str) -> None:
    logger = get_run_logger()
    logger.info(
        "Calculando features por chunk (n_chars, freshness_days, source_quality), "
        "rodando `feast apply` e materializando no online store SQLite (%s).",
        repo_path,
    )
    materialize(repo_path, chunks=df)
    logger.info("Feature store atualizada: o reranking do RAG já lê as features novas.")


def _align_precomputed(
    df: pd.DataFrame, pre_df: pd.DataFrame, vectors: np.ndarray
) -> np.ndarray | None:
    """Vectors in `df` row order, or None if the file does not cover exactly these chunks."""
    if set(df["chunk_id"]) != set(pre_df["chunk_id"]):
        return None
    position = pd.Series(np.arange(len(pre_df)), index=pre_df["chunk_id"].to_numpy())
    return vectors[position.loc[df["chunk_id"].to_numpy()].to_numpy()]


@task(name="obter embeddings (BGE-M3)", cache_policy=NO_CACHE)
def embeddings_task(
    df: pd.DataFrame,
    corpus_version: str,
    use_precomputed: bool,
    embeddings_path: str,
    settings: Settings,
) -> np.ndarray:
    logger = get_run_logger()
    path = Path(embeddings_path)
    if use_precomputed and corpus_version == "v1" and path.exists():
        logger.info("Usando os embeddings pré-computados de %s (versionados no DVC).", path)
        pre_df, vectors = load_embeddings(path)
        aligned = _align_precomputed(df, pre_df, vectors)
        if aligned is not None:
            logger.info("%d vetores de dimensão %d carregados.", *aligned.shape)
            return aligned
        logger.warning(
            "Os chunks de %s não batem com os chunks atuais do corpus; recalculando.", path
        )
    elif use_precomputed and corpus_version == "v1":
        logger.warning("%s não existe (rode `dvc pull`); recalculando os embeddings.", path)
    elif use_precomputed:
        logger.info(
            "Não há embeddings pré-computados para o corpus %s; calculando agora.",
            corpus_version,
        )

    embedder = _make_embedder(settings)
    logger.warning(
        "Calculando %d embeddings com %s no dispositivo %s. Em CPU isso é lento "
        "(dezenas de minutos); com GPU leva poucos minutos.",
        len(df),
        settings.embedding_model,
        getattr(embedder, "device", "?"),
    )
    started = time.perf_counter()
    vectors = np.asarray(embedder.encode(df["text"].tolist()), dtype=np.float32)
    logger.info("Embeddings prontos em %.1fs.", time.perf_counter() - started)
    return vectors


@task(name="indexar no Qdrant", cache_policy=NO_CACHE)
def build_index_task(
    df: pd.DataFrame, vectors: np.ndarray, settings: Settings, qdrant: QdrantMode
) -> int:
    logger = get_run_logger()
    where = "Qdrant em memória" if qdrant == "memory" else f"Qdrant em {settings.qdrant_url}"
    logger.info(
        "Recriando a coleção '%s' no %s com %d pontos (payload = colunas do chunk).",
        settings.qdrant_collection,
        where,
        len(df),
    )
    count = build_index(df, vectors, _qdrant_client(settings, qdrant), settings.qdrant_collection)
    logger.info("Coleção '%s' com %d pontos.", settings.qdrant_collection, count)
    if qdrant == "memory":
        logger.warning("Qdrant em memória: o índice some quando o processo termina.")
    return count


@flow(name="indexacao-corpus", flow_run_name="indexacao-{corpus_version}", log_prints=True)
def indexing_flow(
    corpus_version: Literal["v1", "v2"] = "v1",
    use_precomputed: bool = True,
    qdrant: QdrantMode = "server",
    corpus_root: str = str(DEFAULT_ROOT),
    embeddings_path: str = str(DEFAULT_EMBEDDINGS_PATH),
    feature_repo: str = DEFAULT_REPO_PATH,
) -> int:
    """Corpus -> validated chunks -> Feast features -> embeddings -> Qdrant. Returns points."""
    logger = get_run_logger()
    settings = _settings()
    logger.info("Indexando o corpus %s.", corpus_version)
    df = load_chunks_task(corpus_version, corpus_root)
    validate_chunks_task(df)
    materialize_features_task(df, feature_repo)
    vectors = embeddings_task(df, corpus_version, use_precomputed, embeddings_path, settings)
    count = build_index_task(df, vectors, settings, qdrant)
    logger.info("Indexação concluída: %d pontos.", count)
    return count


# --------------------------------------------------------------------------- training


@task(name="verificar servidor MLflow", cache_policy=NO_CACHE)
def check_mlflow_task(settings: Settings) -> None:
    logger = get_run_logger()
    uri = settings.mlflow_tracking_uri
    logger.info("MLflow em %s.", uri)
    try:
        check_server(uri)
    except Exception as exc:
        raise RuntimeError(
            f"MLflow não responde em {uri} ({exc}). Suba a stack (`make up`) ou use "
            "`--mlflow-uri sqlite:///runtime/mlflow.db`."
        ) from exc


@task(name="carregar perguntas rotuladas", cache_policy=NO_CACHE)
def load_topic_data_task(data_path: str) -> pd.DataFrame:
    logger = get_run_logger()
    df = load_topic_data(data_path)
    logger.info(
        "%d perguntas PT-BR rotuladas em %d tópicos (%s).",
        len(df),
        df["topic"].nunique(),
        data_path,
    )
    return df


@task(name="separar treino e teste (80/20 estratificado)", cache_policy=NO_CACHE)
def split_task(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    logger = get_run_logger()
    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=RANDOM_STATE, stratify=df["topic"]
    )
    logger.info(
        "Treino %d, teste %d (mesma proporção de tópicos nos dois; random_state=%d).",
        len(train_df),
        len(test_df),
        RANDOM_STATE,
    )
    return train_df, test_df


@task(name="treinar classificador (TF-IDF + LogReg)", cache_policy=NO_CACHE)
def train_task(train_df: pd.DataFrame):
    logger = get_run_logger()
    logger.info(
        "Treinando TF-IDF de palavras (1-2-gramas) + caracteres (3-5) com regressão logística."
    )
    return train_topic_classifier(train_df)


@task(name="avaliar classificador (acurácia e fairness)", cache_policy=NO_CACHE)
def evaluate_task(model, test_df: pd.DataFrame) -> dict:
    logger = get_run_logger()
    metrics = evaluate_classifier(model, test_df)
    logger.info("Acurácia no teste: %.3f.", metrics["accuracy"])
    logger.info(
        "Fairness gap: %.3f (melhor tópico %s, pior tópico %s).",
        metrics["fairness_gap"],
        metrics["best_topic"],
        metrics["worst_topic"],
    )
    return metrics


@task(name="explicar com SHAP", cache_policy=NO_CACHE)
def shap_task(model, test_df: pd.DataFrame, out_dir: str) -> Path:
    logger = get_run_logger()
    logger.info("Gerando o resumo SHAP (palavras mais influentes) no conjunto de teste.")
    path = save_shap_summary(model, test_df, Path(out_dir) / "shap_summary.png")
    logger.info("Resumo SHAP salvo; vai como artefato do run no MLflow.")
    return path


@task(name="registrar prompts (MLflow Prompt Registry)", cache_policy=NO_CACHE)
def register_prompts_task(settings: Settings) -> dict[str, int]:
    logger = get_run_logger()
    versions = register_prompts(PROMPTS, settings=settings)
    for variant, version in versions.items():
        logger.info(
            "Prompt '%s' versão %d com alias '%s'.", PROMPT_NAME, version, prompt_alias(variant)
        )
    return versions


@task(name="registrar modelo (MLflow Model Registry)", cache_policy=NO_CACHE)
def register_model_task(model, metrics: dict, shap_png: Path, settings: Settings) -> str:
    logger = get_run_logger()
    logger.info(
        "Logando params, métricas e SHAP no experimento '%s' e registrando nova versão.",
        CLASSIFIER_NAME,
    )
    version = log_and_register_classifier(model, metrics, shap_png, settings=settings)
    champion = champion_version(settings=settings)
    if champion == version:
        logger.info("Versão %s de '%s' agora é a champion.", version, CLASSIFIER_NAME)
    else:
        logger.info(
            "Versão %s registrada, mas a champion continua a versão %s (acurácia maior).",
            version,
            champion,
        )
    return version


@flow(name="treino-classificador", log_prints=True)
def training_flow(mlflow_uri: str | None = None, data_path: str = str(DEFAULT_DATA_PATH)) -> str:
    """Train, evaluate and explain the topic classifier; register it and the prompts.

    Returns the new registered model version.
    """
    settings = _settings(mlflow_uri)
    check_mlflow_task(settings)
    df = load_topic_data_task(data_path)
    train_df, test_df = split_task(df)
    model = train_task(train_df)
    metrics = evaluate_task(model, test_df)
    with tempfile.TemporaryDirectory() as tmp:
        shap_png = shap_task(model, test_df, tmp)
        register_prompts_task(settings)
        return register_model_task(model, metrics, shap_png, settings)


# --------------------------------------------------------------------------- evaluation


@task(name="montar pipeline RAG", cache_policy=NO_CACHE)
def build_rag_task(settings: Settings, qdrant: QdrantMode, embeddings_path: str):
    logger = get_run_logger()
    logger.info(
        "Montando o RAG %s: BGE-M3, %s, classificador champion e prompt do MLflow.",
        settings.rag_variant,
        "Qdrant em memória" if qdrant == "memory" else f"Qdrant em {settings.qdrant_url}",
    )
    return build_eval_pipeline(settings, qdrant=qdrant, embeddings_path=embeddings_path)


@task(name="avaliar RAG no golden set", cache_policy=NO_CACHE)
def run_evaluation_task(pipeline, settings: Settings, golden_path: str) -> EvalResult:
    logger = get_run_logger()
    logger.info(
        "Respondendo as perguntas do golden set (%s) e medindo hit@k; o LLM-as-judge só "
        "roda se houver chave para o provider '%s'.",
        golden_path,
        settings.llm_provider,
    )
    result = run_evaluation(
        settings.rag_variant,
        answer_fn=pipeline.answer,
        settings=settings,
        golden_path=golden_path,
    )
    logger.info("hit@k = %.3f em %d perguntas.", result.hit_at_k, result.n)
    if result.refusal_accuracy is not None:
        logger.info(
            "Taxa de recusa correta nas perguntas fora do corpus: %.2f.", result.refusal_accuracy
        )
    if result.judge_skipped:
        logger.info("Judge pulado (sem credenciais ou provider indisponível).")
    else:
        logger.info(
            "Fidelidade %.2f, relevância %.2f (escala 1-5).",
            result.faithfulness or 0.0,
            result.relevance or 0.0,
        )
    logger.info("Run registrado no experimento 'rag-eval' do MLflow.")
    return result


@flow(name="avaliacao-rag", flow_run_name="avaliacao-{variant}", log_prints=True)
def evaluation_flow(
    variant: Literal["v1", "v2"] = "v1",
    qdrant: QdrantMode = "server",
    mlflow_uri: str | None = None,
    golden_path: str = str(DEFAULT_GOLDEN_PATH),
    embeddings_path: str = str(DEFAULT_EMBEDDINGS_PATH),
) -> EvalResult:
    """Evaluate one RAG variant on the golden set (MLflow experiment `rag-eval`)."""
    settings = _settings(mlflow_uri).model_copy(update={"rag_variant": variant})
    check_mlflow_task(settings)
    pipeline = build_rag_task(settings, qdrant, embeddings_path)
    return run_evaluation_task(pipeline, settings, golden_path)


# --------------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> Any:
    parser = argparse.ArgumentParser(description="Roda os flows Prefect da prática.")
    parser.add_argument("command", choices=["index", "train", "evaluate"])
    parser.add_argument("--version", choices=["v1", "v2"], default="v1", help="Corpus (index).")
    parser.add_argument("--variant", choices=["v1", "v2"], default="v1", help="RAG (evaluate).")
    parser.add_argument(
        "--recompute",
        action="store_true",
        help="index: recalcula os embeddings com BGE-M3 mesmo havendo pré-computados.",
    )
    parser.add_argument(
        "--qdrant",
        choices=["server", "memory"],
        default="server",
        help="memory: Qdrant em memória (sem Docker); padrão: QDRANT_URL.",
    )
    parser.add_argument("--mlflow-uri", default=None, help="Padrão: MLFLOW_TRACKING_URI.")
    args = parser.parse_args(argv)

    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")  # accents on any terminal locale

    if args.command == "index":
        count = indexing_flow(
            corpus_version=args.version, use_precomputed=not args.recompute, qdrant=args.qdrant
        )
        print(f"{count} pontos indexados (corpus {args.version}).")
        return count
    if args.command == "train":
        version = training_flow(mlflow_uri=args.mlflow_uri)
        print(f"Classificador registrado: {CLASSIFIER_NAME} versão {version}.")
        return version
    result = evaluation_flow(variant=args.variant, qdrant=args.qdrant, mlflow_uri=args.mlflow_uri)
    print(json.dumps(asdict(result), indent=2))
    return result


if __name__ == "__main__":
    main()
