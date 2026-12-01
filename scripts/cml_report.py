"""Markdown report comparing the PR's RAG metrics with the committed baseline.

Used by the CI `eval` job (published as a PR comment with CML and written to the job
summary) and by `make etapa-10` locally. Text is in PT-BR for the class.

Each metric gets a status: ⚠️ when the PR is worse than the baseline by more than the
metric's tolerance, ✅ otherwise (better, equal or within the tolerance). Tolerances:
0.05 for hit@k and refusal_accuracy (fractions in [0, 1]) and 0.25 for faithfulness and
relevance, which are LLM-judge means on a 1-5 scale (0.25 there is ~5% of the range,
like 0.05 on a fraction, and absorbs the judge's run-to-run noise). Missing metrics
(None, e.g. judge skipped) show as "—" and get no status.

Baseline layout (`reports/baseline_metrics.json`): v1 metrics at the top level,
other variants under `variants.<name>`; `provider`/`model` at the top level.

CLI:
  python scripts/cml_report.py --baseline reports/baseline_metrics.json \\
      --current reports/metrics_v1.json [--current reports/metrics_v2.json] > report.md
"""

import argparse
import json
import sys
from pathlib import Path

# (key, label, tolerance before a drop counts as a regression)
METRICS: tuple[tuple[str, str, float], ...] = (
    ("hit_at_k", "hit@k", 0.05),
    ("faithfulness", "Faithfulness (1–5)", 0.25),
    ("relevance", "Relevance (1–5)", 0.25),
    ("refusal_accuracy", "Refusal accuracy", 0.05),
)
MISSING = "—"
JUDGE_SKIPPED = (
    "> ℹ️ Judge pulado (sem secret de API no fork): só o retrieval (hit@k) foi avaliado. "
    "Configure `OPENAI_API_KEY` (ou `GEMINI_API_KEY`) nos secrets do repositório "
    "para medir faithfulness, relevance e recusas."
)


def _fmt(value: float | None) -> str:
    return MISSING if value is None else f"{value:.3f}"


def _row(label: str, base: float | None, cur: float | None, tolerance: float) -> str:
    if base is None or cur is None:
        delta, status = MISSING, MISSING
    else:
        diff = round(cur - base, 6)  # avoid 0.75 - 0.8 = -0.05000000000000004
        delta = f"{round(diff, 3) + 0.0:+.3f}"  # + 0.0 turns -0.0 into 0.0
        status = "⚠️" if diff < -tolerance else "✅"
    return f"| {label} | {_fmt(base)} | {_fmt(cur)} | {delta} | {status} |"


def baseline_for(baseline: dict, variant: str | None) -> dict:
    """Baseline metrics for `variant`: `variants.<variant>` if present, else the top level."""
    per_variant = (baseline.get("variants") or {}).get(variant) if variant else None
    return {**baseline, **per_variant} if per_variant else baseline


def render(current: dict, baseline: dict) -> str:
    """Markdown section for one variant: header, metric table and judge-skipped note."""
    variant = current.get("variant")
    base = baseline_for(baseline, variant)
    provider = current.get("provider") or MISSING
    model = current.get("model") or MISSING
    lines = [
        f"### Variante `{variant or MISSING}`",
        "",
        f"Provider: `{provider}` · modelo: `{model}` · "
        f"baseline: `{base.get('provider') or MISSING}` / `{base.get('model') or MISSING}`",
        "",
        "| Métrica | Baseline | PR | Δ | |",
        "|---|---:|---:|---:|:---:|",
    ]
    lines += [_row(label, base.get(key), current.get(key), tol) for key, label, tol in METRICS]
    if current.get("judge_skipped"):
        lines += ["", JUDGE_SKIPPED]
    return "\n".join(lines) + "\n"


def render_many(currents: list[dict], baseline: dict) -> str:
    """Full report: title, one table per variant and the legend."""
    parts = ["## 📊 Avaliação do RAG neste PR", ""]
    parts += [render(current, baseline) for current in currents]
    parts.append(
        "_✅ melhorou, igual ou dentro da tolerância · ⚠️ piorou mais que 0.05 "
        "(hit@k, refusal) ou 0.25 (faithfulness/relevance, escala 1–5) · "
        f"{MISSING} métrica não calculada._\n"
    )
    return "\n".join(parts)


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render the PR metrics vs baseline report.")
    parser.add_argument("--baseline", type=Path, default=Path("reports/baseline_metrics.json"))
    parser.add_argument(
        "--current",
        type=Path,
        action="append",
        required=True,
        help="metrics_<variant>.json from the evaluation (repeat for several variants).",
    )
    parser.add_argument("--output", type=Path, help="Write here instead of stdout.")
    args = parser.parse_args(argv)

    markdown = render_many([_load(p) for p in args.current], _load(args.baseline))
    if args.output:
        args.output.write_text(markdown, encoding="utf-8")
    else:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8")  # emojis on any terminal locale
        sys.stdout.write(markdown)
    return 0


if __name__ == "__main__":
    sys.exit(main())
