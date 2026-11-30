"""LLM-as-judge: faithfulness and relevance of a RAG answer (1-5) and whether it is a refusal."""

import json
import re
from dataclasses import dataclass

import openai

from llmops_recap.config import Settings
from llmops_recap.llm import chat

JUDGE_PROMPT = """You are grading the answer of a documentation assistant.

Question:
{question}

Retrieved context:
{context}

Answer:
{answer}

Score the answer from 1 (worst) to 5 (best) on:
- faithfulness: every claim in the answer is supported by the context (no hallucination).
- relevance: the answer addresses the question.

Also report:
- refused: true if the answer declines to answer or says the information is not
  available (for example "I don't know" or "Não sei com base na documentação"),
  false otherwise.

Reply with JSON only, for example: {{"faithfulness": 4, "relevance": 5, "refused": false}}"""

FIELDS = ("faithfulness", "relevance")


_TRUE = {"true", "yes", "sim", "1"}
_FALSE = {"false", "no", "não", "nao", "0"}


@dataclass(frozen=True)
class JudgeScore:
    faithfulness: int
    relevance: int
    refused: bool | None = None  # None: the judge did not say


def _as_bool(value) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, int | float):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().strip('"').lower()
        if text in _TRUE:
            return True
        if text in _FALSE:
            return False
    return None


def _clamp(value) -> int:
    return max(1, min(5, round(float(value))))


def parse_scores(reply: str) -> JudgeScore:
    """Extract both scores from the judge reply.

    Tolerant to prose or code fences around the JSON, to numbers sent as
    strings or floats, and to out-of-range values (clamped to 1-5).
    Raises `ValueError` when a score cannot be found. `refused` is optional:
    accepts booleans, 0/1 or "true"/"false"-like strings, and is None when absent
    or unreadable (callers then fall back to a phrase heuristic).
    """
    data: dict = {}
    match = re.search(r"\{.*\}", reply, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            data = {}
    scores = {}
    for field in FIELDS:
        value = data.get(field) if isinstance(data, dict) else None
        if value is None:  # fall back to `faithfulness: 4` style text
            found = re.search(rf'"?{field}"?\s*[:=]\s*"?(-?\d+(?:\.\d+)?)', reply, re.IGNORECASE)
            value = found.group(1) if found else None
        try:
            scores[field] = _clamp(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"judge reply has no valid '{field}' score: {reply!r}") from exc
    refused = _as_bool(data.get("refused")) if isinstance(data, dict) else None
    if refused is None:
        found = re.search(r'"?refused"?\s*[:=]\s*"?(true|false|yes|no|1|0)\b', reply, re.IGNORECASE)
        refused = _as_bool(found.group(1)) if found else None
    return JudgeScore(**scores, refused=refused)


def judge_answer(
    question: str,
    context: str,
    answer: str,
    settings: Settings,
    *,
    client: openai.OpenAI | None = None,
) -> JudgeScore:
    """Ask the configured LLM (`settings.judge_model` or the provider default) to grade."""
    prompt = JUDGE_PROMPT.format(question=question, context=context, answer=answer)
    reply = chat(
        [{"role": "user", "content": prompt}],
        settings,
        client=client,
        model=settings.judge_model or settings.resolved_model,
        temperature=0.0,
    )
    return parse_scores(reply)
