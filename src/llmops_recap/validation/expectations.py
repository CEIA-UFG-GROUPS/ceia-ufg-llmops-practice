"""Great Expectations checks for the chunks DataFrame.

Uses GX 1.x with an ephemeral (in-memory) Data Context: nothing is written to disk.
"""

import logging
from dataclasses import dataclass, field

import great_expectations as gx
import great_expectations.expectations as gxe
import pandas as pd
from great_expectations.data_context.types.base import ProgressBarsConfig

from llmops_recap.topics import TOPICS

MIN_TEXT_CHARS = 50
MAX_TEXT_CHARS = 2000
LANGS = ("en", "pt")


@dataclass
class ValidationResult:
    success: bool
    failures: list[str] = field(default_factory=list)


def build_expectations() -> list[gxe.Expectation]:
    """The data contract of `chunks.parquet`."""
    return [
        gxe.ExpectColumnValuesToNotBeNull(column="chunk_id"),
        gxe.ExpectColumnValuesToBeUnique(column="chunk_id"),
        gxe.ExpectColumnValueLengthsToBeBetween(
            column="text", min_value=MIN_TEXT_CHARS, max_value=MAX_TEXT_CHARS
        ),
        gxe.ExpectColumnValuesToBeInSet(column="topic", value_set=list(TOPICS)),
        gxe.ExpectColumnValuesToBeInSet(column="lang", value_set=list(LANGS)),
    ]


def _describe_failure(result) -> str:
    config = result.expectation_config
    column = config.kwargs.get("column")
    info = result.result or {}
    count = info.get("unexpected_count")
    sample = info.get("partial_unexpected_list") or []
    sample_repr = ", ".join(repr(v)[:40] for v in sample[:3])
    detail = f"{count} unexpected value(s)" if count is not None else "failed"
    if sample_repr:
        detail += f", e.g. {sample_repr}"
    if result.exception_info and result.exception_info.get("raised_exception"):
        detail = f"error: {result.exception_info.get('exception_message')}"
    return f"column '{column}': {config.type} -> {detail}"


def validate_chunks(df: pd.DataFrame) -> ValidationResult:
    """Validate the chunks DataFrame; `failures` has one message per failed expectation,
    each naming the offending column."""
    logging.getLogger("great_expectations").setLevel(logging.ERROR)
    context = gx.get_context(mode="ephemeral")
    # Keep the terminal clean: no tqdm bars while metrics are computed.
    context.variables.progress_bars = ProgressBarsConfig(globally=False)
    suite = context.suites.add(gx.ExpectationSuite(name="chunks"))
    for expectation in build_expectations():
        suite.add_expectation(expectation)

    batch = (
        context.data_sources.add_pandas("chunks")
        .add_dataframe_asset("chunks")
        .add_batch_definition_whole_dataframe("all")
        .get_batch(batch_parameters={"dataframe": df})
    )
    run = batch.validate(suite, result_format="SUMMARY")
    failures = [_describe_failure(r) for r in run.results if not r.success]
    return ValidationResult(success=bool(run.success) and not failures, failures=failures)
