"""Data drift report (Evidently) over the deploy gateway's JSONL log.

The gateway logs one line per upstream call (gateway/app.py). Traffic sent with
`monitoring.traffic.send_traffic(..., tag=...)` carries a `traffic_tag`; this module
compares the `reference_tag` window with the `current_tag` window using Evidently's
`DataDriftPreset` over four columns:

  topic        (categorical; no topic -> "none")
  question_len (numerical)
  top_score    (numerical; best retrieval score, drops for out-of-corpus questions)
  latency_ms   (numerical)

Only primary answers count: shadow copies (`is_shadow`) and failed calls (`status` != 200)
are dropped, so the report describes what users actually got.

Run:
  python -m llmops_recap.monitoring.drift --log runtime/logs/requests.jsonl \
      --out reports/drift.html
"""

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pandas.core.dtypes.common as _pd_common

# Evidently ships usage telemetry; keep the class environment quiet and offline.
os.environ.setdefault("DO_NOT_TRACK", "1")

# Evidently 0.7.23 (latest release) imports the private pandas helper
# `infer_dtype_from_object`, removed in pandas 3 (the project is on pandas 3). It is only
# used by a legacy column-type test that this module never runs; restore a minimal
# equivalent so `import evidently` works.
if not hasattr(_pd_common, "infer_dtype_from_object"):

    def _infer_dtype_from_object(dtype):
        if isinstance(dtype, type) and issubclass(dtype, np.generic):
            return dtype
        return _pd_common.pandas_dtype(dtype).type

    _pd_common.infer_dtype_from_object = _infer_dtype_from_object

from evidently import DataDefinition, Dataset, Report  # noqa: E402
from evidently.presets import DataDriftPreset  # noqa: E402

CATEGORICAL_COLUMNS = ["topic"]
NUMERICAL_COLUMNS = ["question_len", "top_score", "latency_ms"]
DRIFT_COLUMNS = CATEGORICAL_COLUMNS + NUMERICAL_COLUMNS
MIN_ROWS = 10


@dataclass
class DriftSummary:
    drift_detected: bool  # True when at least one monitored column drifted
    drifted_columns: list[str]
    report_path: Path


def load_log(log_path: str | Path) -> pd.DataFrame:
    """Gateway log as a DataFrame (malformed lines are skipped)."""
    path = Path(log_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Log do gateway não encontrado em {path}. Envie tráfego pelo gateway antes."
        )
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return pd.DataFrame(rows)


def _window(log: pd.DataFrame, tag: str) -> pd.DataFrame:
    """Primary (non-shadow) HTTP 200 rows of one traffic tag, with the drift columns."""
    required = {"traffic_tag", "is_shadow", "status", *DRIFT_COLUMNS}
    if log.empty or not required <= set(log.columns):
        rows = log.iloc[0:0]
    else:
        mask = (
            (log["traffic_tag"] == tag)
            & (log["is_shadow"] == False)  # noqa: E712 - pandas element-wise comparison
            & (pd.to_numeric(log["status"], errors="coerce") == 200)
        )
        rows = log.loc[mask]
    if len(rows) < MIN_ROWS:
        raise ValueError(
            f"Dados insuficientes para a tag '{tag}': {len(rows)} requisições válidas "
            f"(primárias, HTTP 200); são necessárias pelo menos {MIN_ROWS}. "
            f"Envie mais tráfego com `python -m llmops_recap.monitoring.traffic --tag {tag}`."
        )
    out = pd.DataFrame(
        {
            "topic": rows["topic"].fillna("none").astype(str),
            **{c: pd.to_numeric(rows[c], errors="coerce") for c in NUMERICAL_COLUMNS},
        }
    )
    return out.reset_index(drop=True)


def _drifted_columns(snapshot) -> list[str]:
    """Columns whose per-column drift test failed (Evidently 0.7 `ValueDrift` tests)."""
    drifted = []
    for result in snapshot.tests_results:
        column = result.metric_config.params.get("column")
        if column in DRIFT_COLUMNS and result.status.value == "FAIL":
            drifted.append(column)
    return sorted(set(drifted), key=DRIFT_COLUMNS.index)


def build_drift_report(
    log_path: str | Path,
    out_html: str | Path,
    *,
    reference_tag: str = "reference",
    current_tag: str = "current",
) -> DriftSummary:
    """Compare the `reference_tag` and `current_tag` traffic and save an HTML report."""
    log = load_log(log_path)
    reference = _window(log, reference_tag)
    current = _window(log, current_tag)

    definition = DataDefinition(
        numerical_columns=NUMERICAL_COLUMNS, categorical_columns=CATEGORICAL_COLUMNS
    )
    report = Report([DataDriftPreset(columns=DRIFT_COLUMNS)], include_tests=True)
    snapshot = report.run(
        Dataset.from_pandas(current, data_definition=definition),
        Dataset.from_pandas(reference, data_definition=definition),
    )
    out = Path(out_html)
    out.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(out))

    drifted = _drifted_columns(snapshot)
    return DriftSummary(drift_detected=bool(drifted), drifted_columns=drifted, report_path=out)


def main(argv: list[str] | None = None) -> None:
    import argparse

    from llmops_recap.config import Settings

    parser = argparse.ArgumentParser(description="Evidently drift report over the gateway log.")
    parser.add_argument("--log", type=Path, default=None, help="Default: GATEWAY_LOG_PATH.")
    parser.add_argument("--out", type=Path, default=Path("reports/drift.html"))
    parser.add_argument("--reference-tag", default="reference")
    parser.add_argument("--current-tag", default="current")
    args = parser.parse_args(argv)

    log_path = args.log or Path(Settings().gateway_log_path)
    try:
        summary = build_drift_report(
            log_path, args.out, reference_tag=args.reference_tag, current_tag=args.current_tag
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"Erro: {exc}") from exc
    status = "DRIFT DETECTADO" if summary.drift_detected else "sem drift"
    print(f"{status}; colunas com drift: {', '.join(summary.drifted_columns) or '-'}")
    print(f"Relatório: {summary.report_path}")


if __name__ == "__main__":
    main()
