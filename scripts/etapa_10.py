"""Stage 10 walkthrough: CI/CD for ML with GitHub Actions + CML.

Explains the fork -> PR -> Actions -> CML comment flow, renders locally the same
markdown report the CI posts on the PR (reports/metrics_v*.json vs the baseline) and
prints the commands to open a PR that changes the v2 prompt.

Run with `make etapa-10`. No service, network or API key needed. Output is in PT-BR.
"""

import json
import sys
from pathlib import Path

from cml_report import render_many

BASELINE = Path("reports/baseline_metrics.json")
REPORTS = Path("reports")
DVC_CONFIG = Path(".dvc/config")
WORKFLOW = Path(".github/workflows/ci.yml")


def title(text: str) -> None:
    print(f"\n=== {text} ===")


def explain_flow() -> None:
    title("1. O fluxo: fork -> PR -> GitHub Actions -> comentário do CML")
    steps = [
        "Você faz um fork do repositório e cria uma branch com a sua mudança (ex.: o prompt v2).",
        f"Ao abrir o Pull Request, o GitHub Actions roda o workflow {WORKFLOW.as_posix()}:",
        "  job `test`: uv sync, ruff e pytest -m 'not integration' (sem Docker, GPU ou chave);",
        "  job `eval`: dvc pull do índice e do golden set, BGE-M3 (cache do HF), avaliação de "
        "v1 e v2 com Qdrant em memória e MLflow em SQLite;",
        "  o script scripts/cml_report.py compara as métricas com reports/baseline_metrics.json;",
        "  o CML (`cml comment create`) publica a tabela como comentário no PR.",
        "Sem secret de API no fork, só o retrieval (hit@k) é avaliado: o comentário avisa "
        "'Judge pulado' e o job não falha por isso.",
    ]
    for step in steps:
        print(f"  {step}")
    if DVC_CONFIG.exists() and "CHANGE_ME" in DVC_CONFIG.read_text(encoding="utf-8"):
        print(
            "\n  Atenção: o remote DVC `public` ainda é o placeholder (CHANGE_ME). Enquanto for,"
            "\n  o job `eval` só registra no resumo do Actions que a avaliação foi pulada."
        )


def local_report() -> None:
    title("2. O relatório que o CML vai comentar (gerado aqui, localmente)")
    currents = sorted(REPORTS.glob("metrics_v*.json"))
    if not currents:
        print("  Nenhum reports/metrics_v*.json encontrado. Rode a avaliação antes:")
        print("    make etapa-04")
        print("  (sem a stack no ar: uv run python -m llmops_recap.evaluation.evaluate")
        print("   --variant v1 --qdrant memory --mlflow-uri sqlite:///runtime/mlflow.db)")
        return
    print(f"  Baseline: {BASELINE.as_posix()}")
    print(f"  PR (local): {', '.join(p.as_posix() for p in currents)}\n")
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    metrics = [json.loads(p.read_text(encoding="utf-8")) for p in currents]
    print(render_many(metrics, baseline))
    print("  Mesmo comando do CI:")
    args = " ".join(f"--current {p.as_posix()}" for p in currents)
    print(f"    uv run python scripts/cml_report.py --baseline {BASELINE.as_posix()} {args}")


def pr_commands() -> None:
    title("3. Sua vez: abra um PR que muda o prompt v2")
    commands = [
        "git checkout -b exp/prompt-v2",
        "# edite PROMPTS['v2'] em src/llmops_recap/rag/prompts.py",
        "git commit -am 'feat: tweak prompt v2'",
        "git push -u origin exp/prompt-v2",
        "gh pr create --fill --repo <seu-usuario>/<seu-fork> --base main",
        "# (ou pelo botão 'Compare & pull request', escolhendo o SEU fork como base)",
    ]
    for cmd in commands:
        print(f"  {cmd}")
    print(
        "\n  Abra o PR contra a main do SEU fork: em PRs vindos de fork para o repositório"
        "\n  original o token é só leitura e o CML não consegue comentar (o resumo do job"
        "\n  continua mostrando o relatório)."
    )


def secret_reminder() -> None:
    title("4. Secret da API (para o judge rodar no CI)")
    print("  No fork: Settings > Secrets and variables > Actions > New repository secret")
    print("    Nome: OPENAI_API_KEY   (ou GEMINI_API_KEY)")
    print("  ou pelo terminal: gh secret set OPENAI_API_KEY")
    print("  Sem o secret o CI avalia só hit@k e comenta 'Judge pulado'.")


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # accents and emojis on any terminal
    explain_flow()
    local_report()
    pr_commands()
    secret_reminder()
    return 0


if __name__ == "__main__":
    sys.exit(main())
