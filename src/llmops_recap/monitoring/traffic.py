"""Synthetic traffic generator for the deploy gateway.

Samples questions (with replacement) from a JSONL file (`{"question": ...}` per line) and
POSTs them to the gateway's `/ask`, tagging every request with the `X-Traffic-Tag` header.
The gateway writes the tag to its JSONL log as `traffic_tag`, which is how the drift
report (monitoring/drift.py) splits reference and current traffic.

Run:
  python -m llmops_recap.monitoring.traffic --gateway http://localhost:8000 \
      --questions data/traffic/reference_questions.jsonl --n 50 --tag reference
"""

import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

TRAFFIC_TAG_HEADER = "X-Traffic-Tag"
REQUEST_TIMEOUT_S = 180.0  # the gateway waits up to 120 s for the LLM answer


def load_questions(path: str | Path) -> list[str]:
    """Questions from a JSONL file; blank lines are skipped."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    questions = [json.loads(line)["question"] for line in lines if line.strip()]
    if not questions:
        raise ValueError(f"Nenhuma pergunta encontrada em {path}.")
    return questions


def send_traffic(
    gateway_url: str,
    questions_path: str | Path,
    n: int = 50,
    concurrency: int = 4,
    *,
    tag: str,
    seed: int | None = 0,
    client: httpx.Client | None = None,
) -> int:
    """Send `n` questions sampled with replacement to `gateway_url/ask`.

    Returns how many requests got HTTP 200. Transport errors count as failures and do
    not stop the run. `client` is injectable for tests (e.g. `httpx.MockTransport`).
    """
    questions = load_questions(questions_path)
    sample = random.Random(seed).choices(questions, k=n)
    own_client = client is None
    if client is None:
        client = httpx.Client(timeout=REQUEST_TIMEOUT_S)
    url = f"{gateway_url.rstrip('/')}/ask"
    headers = {TRAFFIC_TAG_HEADER: tag}

    def post(question: str) -> int:
        try:
            return client.post(url, json={"question": question}, headers=headers).status_code
        except httpx.HTTPError:
            return 0

    ok = 0
    try:
        with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
            for done, status in enumerate(pool.map(post, sample), 1):
                ok += status == 200
                # Simple progress line, rewritten in place.
                print(f"\r  [{tag}] {done}/{n} enviadas, {ok} com HTTP 200", end="", flush=True)
        print()
    finally:
        if own_client:
            client.close()
    return ok


def main(argv: list[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Send tagged synthetic traffic to the gateway.")
    parser.add_argument("--gateway", default="http://localhost:8000")
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--tag", required=True, help="Written to the log as traffic_tag.")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    ok = send_traffic(
        args.gateway, args.questions, args.n, args.concurrency, tag=args.tag, seed=args.seed
    )
    print(f"{ok}/{args.n} requisições com HTTP 200 (tag '{args.tag}').")
    if ok == 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
