"""Generate labelled PT-BR questions for the topic classifier with the configured LLM.

Appends lines `{"question", "topic", "lang": "pt"}` to `data/golden/topic_train.jsonl`
(or `--out`). For each topic, half of the questions name the tool/technology and
half only describe the problem. Questions already in the output file are skipped
after normalisation (case, accents, punctuation), so the script can be re-run
topic by topic. Uses `LLM_PROVIDER` from `.env`; transient API errors and
malformed replies are retried with exponential backoff. Review the output by
hand before versioning it.

Usage: uv run python scripts/gen_topic_data.py --per-topic 40 [--topics dvc mcp] [--out PATH]
"""

import argparse
import json
import re
import time
import unicodedata
from pathlib import Path

import openai

from llmops_recap.config import Settings
from llmops_recap.llm import get_client
from llmops_recap.topics import TOPICS

# What each topic covers in the course; also shown as "other topics" so the
# model keeps every question inside a single label.
TOPIC_SCOPE: dict[str, str] = {
    "kubernetes": "Kubernetes, kubectl, kind, Helm: pods, Deployments, Services, Ingress, "
    "autoscaling (HPA), namespaces, resource requests/limits, Secrets/ConfigMaps, nodes, "
    "GPU scheduling",
    "mcp": "Model Context Protocol (MCP): MCP servers and clients, tools/resources/prompts, "
    "fastmcp, stdio vs streamable HTTP transport, exposing functions as tools to LLM "
    "assistants (e.g. Open WebUI), limiting what an agent can do with tools",
    "data-validation": "data quality checks with Great Expectations: expectations, suites, "
    "checkpoints, Data Docs, schema checks, nulls, duplicates, allowed values, ranges, "
    "validating text chunks before indexing",
    "experiment-tracking": "MLflow Tracking: experiments and runs, logging params, metrics "
    "and artifacts, autolog, comparing runs in the UI, tags, reproducing past runs",
    "dvc": "DVC data versioning: dvc add/push/pull/checkout, remotes (S3, MinIO, HTTP), "
    ".dvc files, dvc.yaml stages, dvc repro, dvc.lock, dvc metrics/params",
    "pipelines": "workflow orchestration with Prefect: flows and tasks, retries, schedules "
    "and deployments, task caching, parameters, concurrency, run states in the UI",
    "feature-store": "Feast feature store: entities, feature views, offline/online stores, "
    "materialization, point-in-time joins, online feature retrieval at inference, "
    "training/serving skew",
    "model-registry": "MLflow Model Registry: registered models, versions, aliases such as "
    "champion, loading a model by alias, promoting or rolling back versions, prompt "
    "registry, version metadata and lineage",
    "cicd": "CI/CD with GitHub Actions and CML: workflows, jobs, secrets, checks on pull "
    "requests, dependency caching, building/pushing Docker images, metric reports as PR "
    "comments, quality gates that block a merge",
    "serving": "model serving and inference: vLLM, OpenAI-compatible APIs, FastAPI "
    "endpoints, GPU memory, quantization (AWQ/GPTQ), batching, streaming, "
    "latency/throughput, health checks",
    "deploy-strategies": "release strategies: canary, blue-green, shadow, A/B tests, "
    "traffic split weights in a gateway, gradual rollout, rollback, sticky sessions",
    "monitoring": "production monitoring with Evidently: data drift, concept drift, "
    "reference vs current windows, request logs, latency/error metrics, alerts, answer "
    "quality degrading over time",
    "explainability": "explainability and fairness: SHAP values, local vs global "
    "explanations, feature importance, LinearExplainer, spurious shortcuts, fairness "
    "gaps between groups, bias in model decisions",
}

STYLES: dict[str, str] = {
    "tool": "Every question names the tool, library, command or concept involved once, "
    "naturally (for example one of those listed in the scope). Do not append the "
    "tool name at the end of the question as a label.",
    "problem": "No question names the tool, library or product; describe the problem, "
    "the symptom or the goal, the way a student who does not know the right tool would "
    "ask. Generic domain vocabulary is fine (e.g. contêiner, réplicas, dataset, métricas, "
    "tráfego, versão do modelo), but each question must still be concrete enough that an "
    "expert would assign it to the target topic without hesitation. Do not use the "
    "topic slug either.",
}

PROMPT = """You write realistic questions that MLOps/LLMOps students ask in a course.
Target topic: "{topic}" - {scope}.

Write {n} distinct questions in Brazilian Portuguese with correct accents and spelling.
{style}
Vary the form: how-tos, troubleshooting of an error or symptom, concepts, trade-offs,
comparisons; mostly 8 to 25 words. Do not start most questions with the same words.
Each question must clearly belong to the target topic and NOT to any of these other topics:
{others}

Answer ONLY with a JSON array of strings."""

RETRYABLE = (
    openai.RateLimitError,
    openai.APIConnectionError,
    openai.APITimeoutError,
    openai.InternalServerError,
    ValueError,  # malformed reply (includes json.JSONDecodeError)
)


def normalize(text: str) -> str:
    """Dedup key: lowercase, no accents, no punctuation, single spaces."""
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return " ".join(re.sub(r"[^\w\s]", " ", text).split())


def _parse_questions(text: str) -> list[str]:
    """Extract the JSON array of strings from the model output (tolerates code fences)."""
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end == -1:
        raise ValueError(f"resposta sem array JSON: {text[:200]!r}")
    items = json.loads(text[start : end + 1])
    return [q.strip() for q in items if isinstance(q, str) and q.strip()]


class Generator:
    def __init__(self, settings: Settings, attempts: int = 4) -> None:
        self.client = get_client(settings)
        self.model = settings.resolved_model
        self.attempts = attempts
        self.prompt_tokens = 0
        self.completion_tokens = 0

    def ask(self, prompt: str) -> list[str]:
        """One completion parsed as a list of questions, with retry and backoff."""
        for attempt in range(1, self.attempts + 1):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.9,
                )
                if response.usage:
                    self.prompt_tokens += response.usage.prompt_tokens
                    self.completion_tokens += response.usage.completion_tokens
                return _parse_questions(response.choices[0].message.content or "")
            except RETRYABLE as exc:
                if attempt == self.attempts:
                    raise
                wait = 2**attempt
                print(f"  tentativa {attempt} falhou ({type(exc).__name__}); nova em {wait}s")
                time.sleep(wait)
        return []


def generate_topic(gen: Generator, topic: str, per_topic: int, seen: set[str]) -> list[dict]:
    """`per_topic` new questions for `topic`, half per style, skipping duplicates in `seen`."""
    others = "\n".join(f"- {t}: {s}" for t, s in TOPIC_SCOPE.items() if t != topic)
    rows: list[dict] = []
    for i, (style_name, style) in enumerate(STYLES.items()):
        n = per_topic // 2 if i == 0 else per_topic - per_topic // 2
        prompt = PROMPT.format(
            topic=topic, scope=TOPIC_SCOPE[topic], n=n + 5, style=style, others=others
        )
        kept = 0
        for question in gen.ask(prompt):
            key = normalize(question)
            if kept == n or key in seen:
                continue
            seen.add(key)
            rows.append({"question": question, "topic": topic, "lang": "pt"})
            kept += 1
        print(f"{topic:<20} {style_name:<8}: {kept}/{n} perguntas novas")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-topic", type=int, default=40)
    parser.add_argument("--topics", nargs="+", choices=TOPICS, default=list(TOPICS))
    parser.add_argument("--out", type=Path, default=Path("data/golden/topic_train.jsonl"))
    args = parser.parse_args()

    seen: set[str] = set()
    if args.out.exists():
        with args.out.open(encoding="utf-8") as f:
            seen = {normalize(json.loads(line)["question"]) for line in f if line.strip()}

    gen = Generator(Settings())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for topic in args.topics:
        rows = generate_topic(gen, topic, args.per_topic, seen)
        # Written per topic so an interrupted run keeps what it already generated.
        with args.out.open("a", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(
        f"Tokens: {gen.prompt_tokens} de entrada, {gen.completion_tokens} de saída "
        f"(modelo {gen.model})"
    )


if __name__ == "__main__":
    main()
