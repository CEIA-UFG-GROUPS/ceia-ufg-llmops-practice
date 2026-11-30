"""Stage 05 walkthrough: the MLflow Model Registry and Prompt Registry.

Shows every version of the topic classifier (with its test metrics and which one holds
the `champion` alias) and every version of the RAG system prompt with its aliases.

Run with `make etapa-05` (needs MLflow up and `make etapa-03` done). MLflow comes from
MLFLOW_TRACKING_URI; pass another URI as the first argument, e.g.
`uv run python scripts/etapa_05.py sqlite:///runtime/mlflow.db`.
Output is in PT-BR for the class.
"""

import sys

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from llmops_recap.config import Settings
from llmops_recap.tracking.registry import (
    CHAMPION_ALIAS,
    CLASSIFIER_NAME,
    PROMPT_NAME,
    check_server,
    prompt_alias,
)

VARIANTS = ("v1", "v2")


def title(text: str) -> None:
    print(f"\n=== {text} ===")


def _alias_target(get_by_alias, name: str, alias: str) -> str | None:
    try:
        return str(get_by_alias(name, alias).version)
    except MlflowException:
        return None


def show_classifier(client: MlflowClient) -> None:
    title(f"1. Model Registry: '{CLASSIFIER_NAME}'")
    versions = sorted(
        client.search_model_versions(f"name='{CLASSIFIER_NAME}'"), key=lambda mv: int(mv.version)
    )
    if not versions:
        print("  Nenhuma versão registrada. Rode `make etapa-03` (flow de treino).")
        return
    champion = _alias_target(client.get_model_version_by_alias, CLASSIFIER_NAME, CHAMPION_ALIAS)
    print(f"  {'versão':<7} {'accuracy':>8} {'fairness_gap':>12}  alias")
    for mv in versions:
        metrics = client.get_run(mv.run_id).data.metrics if mv.run_id else {}
        acc = metrics.get("accuracy", float("nan"))
        gap = metrics.get("fairness_gap", float("nan"))
        alias = CHAMPION_ALIAS if str(mv.version) == champion else ""
        print(f"  {mv.version:<7} {acc:>8.3f} {gap:>12.3f}  {alias}")
    print(f"\n  O RAG carrega models:/{CLASSIFIER_NAME}@{CHAMPION_ALIAS} -> versão {champion}.")
    print("  O alias só avança quando um novo treino tem accuracy >= à da champion atual.")


def show_prompts(client: MlflowClient) -> None:
    title(f"2. Prompt Registry: '{PROMPT_NAME}'")
    try:
        versions = sorted(client.search_prompt_versions(PROMPT_NAME), key=lambda p: p.version)
    except MlflowException:
        versions = []
    if not versions:
        print("  Nenhum prompt registrado. Rode `make etapa-03` (flow de treino).")
        return
    aliases: dict[str, list[str]] = {}
    for variant in VARIANTS:
        alias = prompt_alias(variant)
        target = _alias_target(client.get_prompt_version_by_alias, PROMPT_NAME, alias)
        if target is not None:
            aliases.setdefault(target, []).append(alias)
    for pv in versions:
        tags = ", ".join(aliases.get(str(pv.version), [])) or "-"
        print(f"  versão {pv.version}  aliases: {tags:<14} {pv.commit_message or ''}")
    for variant in VARIANTS:
        alias = prompt_alias(variant)
        print(f"\n  prompts:/{PROMPT_NAME}@{alias} (usado pelo RAG {variant}):")
        try:
            template = mlflow.genai.load_prompt(
                f"prompts:/{PROMPT_NAME}@{alias}", link_to_model=False, cache_ttl_seconds=0
            ).template
        except MlflowException:
            print("    (alias não definido)")
            continue
        for line in template.splitlines():
            print(f"    | {line}")


def main(argv: list[str]) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # accents on any terminal locale
    uri = argv[0] if argv else Settings().mlflow_tracking_uri
    try:
        check_server(uri)
    except Exception as exc:  # noqa: BLE001 - any failure means "MLflow is not up"
        print(f"MLflow não responde em {uri} ({exc}). Suba a stack com `make up`.")
        return 1
    mlflow.set_tracking_uri(uri)
    print(f"MLflow: {uri}")
    client = MlflowClient()
    show_classifier(client)
    show_prompts(client)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
