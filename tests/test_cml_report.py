import importlib.util
import json
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("cml_report", ROOT / "scripts" / "cml_report.py")
cml_report = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cml_report)
render, render_many, main = cml_report.render, cml_report.render_many, cml_report.main

BASELINE = {
    "variant": "v1",
    "hit_at_k": 0.9,
    "faithfulness": 4.5,
    "relevance": 4.5,
    "refusal_accuracy": 0.5,
    "provider": "openai",
    "model": "gpt-4.1-mini",
    "variants": {"v2": {"hit_at_k": 0.8, "faithfulness": 4.0, "relevance": 4.0}},
}


def _row(markdown: str, label: str) -> str:
    return next(line for line in markdown.splitlines() if line.startswith(f"| {label} |"))


def test_regression_flagged():
    assert "⚠️" in render({"hit_at_k": 0.6}, {"hit_at_k": 0.8})


def test_judge_skipped_line():
    assert "Judge pulado" in render({"hit_at_k": 0.8, "judge_skipped": True}, {"hit_at_k": 0.8})


def test_improvement_equal_and_small_drop_are_ok():
    assert _row(render({"hit_at_k": 0.85}, {"hit_at_k": 0.8}), "hit@k").endswith("| +0.050 | ✅ |")
    assert "✅" in _row(render({"hit_at_k": 0.8}, {"hit_at_k": 0.8}), "hit@k")
    # exactly the tolerance is not a regression (no float noise: 0.75 - 0.8)
    assert "✅" in _row(render({"hit_at_k": 0.75}, {"hit_at_k": 0.8}), "hit@k")
    assert "Judge pulado" not in render({"hit_at_k": 0.8}, {"hit_at_k": 0.8})
    # a tiny drop rounds to zero without a minus sign
    assert "| +0.000 | ✅ |" in _row(render({"hit_at_k": 0.97695}, {"hit_at_k": 0.977}), "hit@k")


def test_judge_metrics_use_wider_tolerance():
    base = {"faithfulness": 4.5, "relevance": 4.5}
    md = render({"faithfulness": 4.3, "relevance": 4.2}, base)
    assert "✅" in _row(md, "Faithfulness (1–5)")  # -0.2 on a 1-5 scale: noise
    assert "⚠️" in _row(md, "Relevance (1–5)")  # -0.3 > 0.25


def test_none_metrics_show_dash():
    md = render({"hit_at_k": 0.9, "faithfulness": None, "judge_skipped": True}, BASELINE)
    assert _row(md, "Faithfulness (1–5)") == "| Faithfulness (1–5) | 4.500 | — | — | — |"
    # missing in the baseline too
    assert _row(render({"refusal_accuracy": 1.0}, {}), "Refusal accuracy") == (
        "| Refusal accuracy | — | 1.000 | — | — |"
    )


def test_header_has_variant_provider_and_model():
    md = render({"variant": "v1", "provider": "gemini", "model": "gemini-2.5-flash"}, BASELINE)
    assert "### Variante `v1`" in md
    assert "Provider: `gemini` · modelo: `gemini-2.5-flash`" in md
    assert "baseline: `openai` / `gpt-4.1-mini`" in md


def test_multiple_variants_compare_with_their_own_baseline():
    md = render_many(
        [{"variant": "v1", "hit_at_k": 0.9}, {"variant": "v2", "hit_at_k": 0.7}], BASELINE
    )
    v1, v2 = md.split("### Variante `v2`")
    assert "### Variante `v1`" in v1
    assert _row(v1, "hit@k") == "| hit@k | 0.900 | 0.900 | +0.000 | ✅ |"
    assert _row(v2, "hit@k") == "| hit@k | 0.800 | 0.700 | -0.100 | ⚠️ |"
    # v2 inherits what its own entry lacks (refusal baseline, provider) from the top level
    assert "| Refusal accuracy | 0.500 |" in v2 and "baseline: `openai`" in v2


def test_cli_writes_report_file(tmp_path, capsys):
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps(BASELINE), encoding="utf-8")
    currents = []
    for variant, hit in (("v1", 0.9), ("v2", 0.6)):
        path = tmp_path / f"metrics_{variant}.json"
        path.write_text(
            json.dumps({"variant": variant, "hit_at_k": hit, "judge_skipped": True}),
            encoding="utf-8",
        )
        currents += ["--current", str(path)]
    out = tmp_path / "report.md"

    assert main(["--baseline", str(baseline), *currents, "--output", str(out)]) == 0
    text = out.read_text(encoding="utf-8")
    assert "### Variante `v1`" in text and "### Variante `v2`" in text
    assert "⚠️" in text and "Judge pulado" in text

    assert main(["--baseline", str(baseline), *currents]) == 0
    assert capsys.readouterr().out == text


def test_cli_renders_committed_baseline_against_itself(capsys):
    """The real baseline file parses and compares cleanly with itself."""
    baseline_path = ROOT / "reports" / "baseline_metrics.json"
    assert main(["--baseline", str(baseline_path), "--current", str(baseline_path)]) == 0
    out = capsys.readouterr().out
    assert "⚠️" not in out.split("_✅")[0] and out.count("+0.000 | ✅") == 4


# --- .github/workflows/ci.yml ---------------------------------------------------------


def _workflow() -> dict:
    return yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))


def test_workflow_triggers_jobs_and_permissions():
    wf = _workflow()
    triggers = wf[True]  # PyYAML (YAML 1.1) parses the `on:` key as True
    assert "pull_request" in triggers and "workflow_dispatch" in triggers
    assert wf["concurrency"]["cancel-in-progress"] is True
    assert wf["permissions"] == {"contents": "read"}
    assert set(wf["jobs"]) == {"test", "eval"}
    assert wf["jobs"]["eval"]["needs"] == "test"
    assert wf["jobs"]["eval"]["permissions"] == {"contents": "read", "pull-requests": "write"}

    test_runs = " ".join(s.get("run", "") for s in wf["jobs"]["test"]["steps"])
    assert "uv sync --frozen" in test_runs and "ruff check" in test_runs
    assert 'pytest -m "not integration"' in test_runs

    eval_steps = wf["jobs"]["eval"]["steps"]
    eval_runs = " ".join(s.get("run", "") for s in eval_steps)
    assert "CHANGE_ME" in eval_runs and "dvc pull -r public" in eval_runs
    assert "--qdrant memory" in eval_runs and "cml comment create" in eval_runs
    assert "GITHUB_STEP_SUMMARY" in eval_runs
    comment = next(s for s in eval_steps if "cml comment" in s.get("run", ""))
    assert comment["env"]["REPO_TOKEN"] == "${{ secrets.GITHUB_TOKEN }}"


def test_workflow_actions_are_pinned_to_exact_versions():
    wf = _workflow()
    uses = [s["uses"] for job in wf["jobs"].values() for s in job["steps"] if "uses" in s]
    assert {u.split("@")[0] for u in uses} >= {
        "actions/checkout",
        "astral-sh/setup-uv",
        "actions/cache",
        "iterative/setup-cml",
    }
    for ref in uses:
        assert re.fullmatch(r"[\w.-]+/[\w.-]+@v\d+\.\d+\.\d+", ref), ref
    cml = next(s for s in wf["jobs"]["eval"]["steps"] if s.get("uses", "").startswith("iterative"))
    assert re.fullmatch(r"\d+\.\d+\.\d+", cml["with"]["version"])
