"""RAG evaluation over the golden set: retrieval hit@k plus optional LLM-as-judge.

`answer_fn(question)` returns the RAG answer as an object or dict with `answer`
and `hits` (each hit has `source` and `text`), e.g. `RagPipeline.answer`.

Golden items may set `"out_of_scope": true` (default false): questions the corpus
cannot answer, with `expected_sources: []`. The assistant should refuse them.

- hit@k: fraction of in-scope questions with at least one `expected_sources`
  entry among the sources of the top-k hits (out-of-scope items are ignored).
- judge: mean faithfulness and relevance (1-5) over in-scope questions.
- refusal_accuracy: fraction of out-of-scope questions whose answer is a refusal
  ("não sei" / "I don't know" or equivalent). The judge's `refused` flag decides
  when available; otherwise `is_refusal` (a PT/EN phrase heuristic). None when
  the golden set has no out-of-scope items. With `use_judge=None` the judge
  runs only when the provider is usable without asking: openai/gemini need their
  API key; vllm needs no key, so it always counts as "has a judge" (a vLLM that
  is not running is reported and the judge skipped). Without a judge, as in CI
  on forks without secrets, only hit@k and the heuristic refusal_accuracy are
  computed and `judge_skipped` is True.
- retrieval-only: an `answer_fn` may return `answer=None` (no LLM call, see
  `retrieval_only_answer_fn`). Such items count for hit@k only; with no answers
  at all refusal_accuracy is None. The CLI does this automatically when the
  provider has no credentials (CI on a fork without secrets).

Results go to `reports/metrics_{variant}.json` (also with `provider` and `model`)
and to a run in the MLflow experiment `rag-eval` (params `variant`, `provider`,
`model`, `prompt_sha`).

CLI (builds the RagPipeline; `--qdrant memory` needs no Docker):
  python -m llmops_recap.evaluation.evaluate --variant v1 [--qdrant memory] [--mlflow-uri URI]
"""

import hashlib
import json
import logging
import unicodedata
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mlflow

from llmops_recap.config import Settings
from llmops_recap.evaluation.judge import judge_answer
from llmops_recap.index.store import DEFAULT_EMBEDDINGS_PATH
from llmops_recap.llm import LLMError
from llmops_recap.tracking.registry import load_prompt

logger = logging.getLogger(__name__)

EVAL_EXPERIMENT = "rag-eval"
DEFAULT_GOLDEN_PATH = Path("data/golden/golden_set.jsonl")
DEFAULT_REPORTS_DIR = Path("reports")


@dataclass(frozen=True)
class EvalResult:
    variant: str
    n: int
    hit_at_k: float
    faithfulness: float | None
    relevance: float | None
    judge_skipped: bool
    refusal_accuracy: float | None = None


# Lowercase and accent-free (see `_normalize`); matched as substrings.
REFUSAL_PHRASES = (
    # PT
    "nao sei",
    "nao tenho informac",
    "nao ha informac",
    "nao encontrei",
    "nao consta",
    "nao esta no contexto",
    "nao estao no contexto",
    "o contexto nao",
    "os trechos nao",
    "a documentacao disponivel nao",
    "nao e possivel responder",
    "nao consigo responder",
    "nao posso responder",
    "nao menciona",
    "nao aborda",
    # EN
    "i don't know",
    "i do not know",
    "i don't have information",
    "i do not have information",
    "not in the context",
    "the context does not",
    "the context doesn't",
    "the provided context does not",
    "the provided documentation does not",
    "no information about",
    "not mentioned in",
    "cannot answer",
    "can't answer",
    "unable to answer",
    "does not mention",
    "doesn't mention",
)


def _normalize(text: str) -> str:
    text = text.replace("’", "'").lower()
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def is_refusal(answer: str) -> bool:
    """Phrase heuristic (PT/EN) for answers that decline: used when there is no judge."""
    text = _normalize(answer)
    return any(phrase in text for phrase in REFUSAL_PHRASES)


def _get(obj: Any, key: str) -> Any:
    """Field access for both dicts and objects (pydantic models, dataclasses)."""
    return obj[key] if isinstance(obj, dict) else getattr(obj, key)


def hit_at_k(hits: Iterable[Any], expected_sources: Iterable[str], k: int) -> bool:
    """True if any of the first `k` hits comes from one of `expected_sources`."""
    top = {_get(h, "source") for h in list(hits)[:k]}
    return not top.isdisjoint(expected_sources)


def has_judge(settings: Settings) -> bool:
    """Whether the configured provider can run the judge (vllm needs no key)."""
    provider = settings.llm_provider
    if provider == "openai":
        return bool(settings.openai_api_key)
    if provider == "gemini":
        return bool(settings.gemini_api_key)
    return provider == "vllm"


def load_golden(path: str | Path) -> list[dict]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def _mean(values: list[int]) -> float | None:
    return sum(values) / len(values) if values else None


def run_evaluation(
    variant: str,
    *,
    answer_fn: Callable[[str], Any],
    settings: Settings,
    golden_path: str | Path = DEFAULT_GOLDEN_PATH,
    k: int = 5,
    use_judge: bool | None = None,
    reports_dir: str | Path = DEFAULT_REPORTS_DIR,
) -> EvalResult:
    """Evaluate `answer_fn` on the golden set; log to MLflow and write the JSON report."""
    golden = load_golden(golden_path)
    judge_on = has_judge(settings) if use_judge is None else use_judge

    hits_ok = 0
    n_in_scope = 0
    refusals: list[bool] = []
    faith: list[int] = []
    relev: list[int] = []
    for item in golden:
        out_of_scope = bool(item.get("out_of_scope", False))
        result = answer_fn(item["question"])
        hits = list(_get(result, "hits"))
        answer = _get(result, "answer")
        if not out_of_scope:
            n_in_scope += 1
            hits_ok += hit_at_k(hits, item["expected_sources"], k)
        if answer is None:  # retrieval-only: nothing to judge or to check for refusal
            continue
        score = None
        if judge_on:
            context = "\n\n".join(_get(h, "text") for h in hits[:k])
            try:
                score = judge_answer(item["question"], context, answer, settings)
            except LLMError as exc:
                if use_judge:  # judge explicitly requested: surface the failure
                    raise
                logger.warning("Judge unavailable (%s); evaluating retrieval only", exc)
                judge_on = False
                faith.clear()
                relev.clear()
            except ValueError as exc:
                logger.warning("Ignoring unparseable judge reply: %s", exc)
        if out_of_scope:
            judged = score.refused if score is not None else None
            refusals.append(is_refusal(answer) if judged is None else judged)
        elif score is not None:
            faith.append(score.faithfulness)
            relev.append(score.relevance)

    eval_result = EvalResult(
        variant=variant,
        n=len(golden),
        hit_at_k=hits_ok / n_in_scope if n_in_scope else 0.0,
        faithfulness=_mean(faith) if judge_on else None,
        relevance=_mean(relev) if judge_on else None,
        judge_skipped=not judge_on,
        refusal_accuracy=sum(refusals) / len(refusals) if refusals else None,
    )
    n = eval_result.n
    if eval_result.judge_skipped:
        logger.info("judge skipped: no credentials for provider '%s'", settings.llm_provider)

    report = {
        **asdict(eval_result),
        "k": k,
        "n_out_of_scope": len(refusals),
        "provider": settings.llm_provider,
        "model": settings.resolved_model,
    }
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / f"metrics_{variant}.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    prompt = load_prompt(variant, settings=settings)
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(EVAL_EXPERIMENT)
    with mlflow.start_run(run_name=f"eval-{variant}"):
        mlflow.log_params(
            {
                "variant": variant,
                "provider": settings.llm_provider,
                "model": settings.resolved_model,
                "prompt_sha": hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:12],
                "k": k,
                "judge_skipped": eval_result.judge_skipped,
            }
        )
        metrics = {"hit_at_k": eval_result.hit_at_k, "n": n}
        if eval_result.refusal_accuracy is not None:
            metrics["refusal_accuracy"] = eval_result.refusal_accuracy
        if not eval_result.judge_skipped:
            metrics |= {
                m: v
                for m, v in (
                    ("faithfulness", eval_result.faithfulness),
                    ("relevance", eval_result.relevance),
                )
                if v is not None
            }
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(report_path))
    return eval_result


def retrieval_only_answer_fn(pipeline: Any) -> Callable[[str], dict]:
    """`answer_fn` that classifies and retrieves but never calls the LLM (`answer=None`)."""

    def answer(question: str) -> dict:
        topic, proba = pipeline.classify(question)
        return {"answer": None, "hits": pipeline.retrieve(question, topic, proba)}

    return answer


def build_eval_pipeline(
    settings: Settings,
    *,
    qdrant: str = "server",
    embeddings_path: str | Path = DEFAULT_EMBEDDINGS_PATH,
    embedder: Any | None = None,
):
    """RagPipeline for the evaluation CLI.

    `qdrant="server"` uses `QDRANT_URL`; `qdrant="memory"` loads the pre-computed
    embeddings into an in-memory Qdrant, so the evaluation runs without Docker.
    """
    from qdrant_client import QdrantClient

    from llmops_recap.index.store import build_index, load_embeddings
    from llmops_recap.rag.service import build_pipeline_from_settings

    client = None
    if qdrant == "memory":
        df, vectors = load_embeddings(embeddings_path)
        client = QdrantClient(":memory:")
        count = build_index(df, vectors, client, settings.qdrant_collection)
        logger.info("Loaded %d chunks from %s into in-memory Qdrant", count, embeddings_path)
    return build_pipeline_from_settings(settings, embedder=embedder, qdrant=client)


def main(argv: list[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate a RAG variant on the golden set.")
    parser.add_argument("--variant", choices=["v1", "v2"], required=True)
    parser.add_argument(
        "--qdrant",
        choices=["server", "memory"],
        default="server",
        help="memory: load data/index/embeddings.parquet into an in-memory Qdrant.",
    )
    parser.add_argument("--embeddings", type=Path, default=DEFAULT_EMBEDDINGS_PATH)
    parser.add_argument("--mlflow-uri", default=None, help="Default: MLFLOW_TRACKING_URI.")
    parser.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN_PATH)
    parser.add_argument("--k", type=int, default=5)
    judge = parser.add_mutually_exclusive_group()
    judge.add_argument("--judge", dest="use_judge", action="store_true", default=None)
    judge.add_argument("--no-judge", dest="use_judge", action="store_false")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2", "huggingface_hub", "openai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    update: dict[str, Any] = {"rag_variant": args.variant}
    if args.mlflow_uri:
        update["mlflow_tracking_uri"] = args.mlflow_uri
    settings = Settings().model_copy(update=update)

    pipeline = build_eval_pipeline(settings, qdrant=args.qdrant, embeddings_path=args.embeddings)
    answer_fn = pipeline.answer
    if args.use_judge is not True and not has_judge(settings):
        logger.warning(
            "No credentials for provider '%s': retrieval-only evaluation (hit@k), no LLM calls",
            settings.llm_provider,
        )
        answer_fn = retrieval_only_answer_fn(pipeline)
    result = run_evaluation(
        args.variant,
        answer_fn=answer_fn,
        settings=settings,
        golden_path=args.golden,
        k=args.k,
        use_judge=args.use_judge,
    )
    print(json.dumps(asdict(result), indent=2))


if __name__ == "__main__":
    main()
