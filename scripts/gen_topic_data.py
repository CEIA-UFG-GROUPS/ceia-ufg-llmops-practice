"""Generate labelled questions for the topic classifier with the configured LLM.

Writes `data/golden/topic_train.jsonl` lines `{"question", "topic", "lang"}`,
half in PT-BR and half in English per topic. Uses `LLM_PROVIDER` from `.env`.
Review the output by hand before versioning it.

Usage: uv run python scripts/gen_topic_data.py --per-topic 20 [--out PATH]
"""

import argparse
import json
from pathlib import Path

from llmops_recap.config import Settings
from llmops_recap.llm import chat
from llmops_recap.topics import TOPICS

LANG_NAMES = {"pt": "Brazilian Portuguese (with correct accents)", "en": "English"}

PROMPT = """You write realistic questions that MLOps/LLMOps students ask.
Topic slug: "{topic}".
Write {n} distinct questions in {lang_name} about this topic.
Vary style and vocabulary: practical how-tos, troubleshooting, concepts and trade-offs.
Do not start every question with the tool name, and avoid repeating the topic slug literally.
Answer ONLY with a JSON array of strings."""


def _parse_questions(text: str) -> list[str]:
    """Extract the JSON array of strings from the model output (tolerates code fences)."""
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end == -1:
        raise ValueError(f"resposta sem array JSON: {text[:200]!r}")
    items = json.loads(text[start : end + 1])
    return [q.strip() for q in items if isinstance(q, str) and q.strip()]


def generate(per_topic: int, settings: Settings) -> list[dict]:
    rows: list[dict] = []
    for topic in TOPICS:
        for lang, n in (("pt", per_topic // 2), ("en", per_topic - per_topic // 2)):
            prompt = PROMPT.format(topic=topic, n=n, lang_name=LANG_NAMES[lang])
            reply = chat([{"role": "user", "content": prompt}], settings, temperature=0.7)
            questions = _parse_questions(reply)[:n]
            rows.extend({"question": q, "topic": topic, "lang": lang} for q in questions)
            print(f"{topic:<20} {lang}: {len(questions)} perguntas")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-topic", type=int, default=20)
    parser.add_argument("--out", type=Path, default=Path("data/golden/topic_train.jsonl"))
    args = parser.parse_args()

    rows = generate(args.per_topic, Settings())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{len(rows)} perguntas salvas em {args.out}")


if __name__ == "__main__":
    main()
