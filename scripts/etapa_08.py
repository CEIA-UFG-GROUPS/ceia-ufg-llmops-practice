"""Stage 08 walkthrough: deploy strategies through the gateway (canary, blue-green, shadow).

Assumes the whole stack is up (`make up`, Task 11): the gateway on GATEWAY_URL (default
http://localhost:8000) in front of rag-v1 (8101) and rag-v2 (8102). The shadow step reads
the gateway's JSONL log from Settings.gateway_log_path (default
runtime/logs/requests.jsonl), so the gateway must write it where this script can see it
(the compose stack mounts runtime/ into the gateway container).

Every question costs one LLM call (two in shadow mode). The original gateway config is
restored at the end. Output is in PT-BR for the class.
"""

import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import httpx

from llmops_recap.config import Settings

GATEWAY_URL = os.environ.get("GATEWAY_URL", "http://localhost:8000").rstrip("/")
QUESTIONS = [
    "O que é DVC e para que serve?",
    "Como registrar um modelo no MLflow Model Registry?",
    "O que é um feature store?",
    "Como funciona um deploy canary?",
    "Para que serve o Great Expectations?",
    "Como o Prefect orquestra pipelines?",
    "O que é data drift e como detectar?",
    "Como o SHAP explica a predição de um modelo?",
    "O que é o Model Context Protocol (MCP)?",
    "Como expor um modelo com vLLM?",
]
SHADOW_WAIT_S = 40  # shadow copies run after the primary answer, with a 30 s timeout


def title(text: str) -> None:
    print(f"\n=== {text} ===")


def put_config(client: httpx.Client, **update) -> dict:
    r = client.put("/admin/config", json=update)
    r.raise_for_status()
    cfg = r.json()
    print(f"  PUT /admin/config {update} -> {cfg}")
    return cfg


def ask(client: httpx.Client, question: str) -> tuple[str, int]:
    r = client.post("/ask", json={"question": question})
    return r.headers.get("X-Variant", "?"), r.status_code


def send_batch(client: httpx.Client, n: int, workers: int = 4) -> Counter:
    questions = [QUESTIONS[i % len(QUESTIONS)] for i in range(n)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda q: ask(client, q), questions))
    errors = [status for _, status in results if status != 200]
    if errors:
        print(f"  Atenção: {len(errors)} respostas com erro (HTTP {sorted(set(errors))}).")
    return Counter(variant for variant, _ in results)


def show_distribution(counts: Counter) -> None:
    total = sum(counts.values())
    for variant in ("v1", "v2"):
        n = counts.get(variant, 0)
        print(f"  X-Variant {variant}: {n:>3}/{total}  {'#' * n}")


def read_log_since(path: Path, since: str) -> list[dict]:
    if not path.exists():
        return []
    entries = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return [e for e in entries if e.get("ts", "") >= since]


def canary(client: httpx.Client) -> None:
    title("2. Canary: 10% do tráfego para a v2")
    put_config(client, mode="canary", canary_weight=10)
    print("  Enviando 20 perguntas...")
    show_distribution(send_batch(client, 20))
    print("  Com só 20 requisições a proporção oscila: 10% é a probabilidade, não uma cota.")

    title("3. Canary: aumentando para 50%")
    put_config(client, canary_weight=50)
    print("  Enviando 20 perguntas...")
    show_distribution(send_batch(client, 20))
    print("  Se as métricas da v2 estiverem boas, o próximo passo seria 100% (promoção).")


def blue_green(client: httpx.Client) -> None:
    title("4. Blue-green: todo o tráfego em uma variante, troca instantânea")
    put_config(client, mode="blue_green", active="v1")
    show_distribution(send_batch(client, 5))
    print("  Trocando a variante ativa (o 'switch' do blue-green):")
    put_config(client, active="v2")
    show_distribution(send_batch(client, 5))
    print("  Rollback é a mesma operação no sentido contrário: active=v1.")


def shadow(client: httpx.Client, log_path: Path) -> None:
    title("5. Shadow: v1 responde, v2 recebe uma cópia só para comparação")
    since = datetime.now(UTC).isoformat()
    put_config(client, mode="shadow", active="v1")
    show_distribution(send_batch(client, 3, workers=1))
    print(f"  Aguardando as cópias shadow aparecerem no log ({log_path})...")
    deadline = time.monotonic() + SHADOW_WAIT_S
    shadows: list[dict] = []
    while time.monotonic() < deadline:
        shadows = [e for e in read_log_since(log_path, since) if e.get("is_shadow")]
        if len(shadows) >= 3:
            break
        time.sleep(1)
    if not shadows:
        print("  Nenhuma entrada shadow encontrada. O gateway grava o log em outro lugar?")
        print("  Confira GATEWAY_LOG_PATH e o volume runtime/ do compose.")
        return
    print(f"  {'variante':<9} {'shadow':<7} {'status':<7} {'tópico':<20} {'top_score':>9}")
    for e in read_log_since(log_path, since):
        score = "-" if e.get("top_score") is None else f"{e['top_score']:.3f}"
        print(
            f"  {e['variant']:<9} {str(e['is_shadow']):<7} {e['status']!s:<7} "
            f"{e.get('topic') or '-':<20} {score:>9}"
        )
    print("  O usuário só viu a resposta da v1; a v2 foi exercitada com tráfego real sem risco.")


def main() -> None:
    log_path = Path(Settings().gateway_log_path)
    with httpx.Client(base_url=GATEWAY_URL, timeout=180) as client:
        title(f"1. Configuração atual do gateway ({GATEWAY_URL})")
        try:
            original = client.get("/admin/config").json()
        except httpx.HTTPError as exc:
            print(f"  Gateway inacessível em {GATEWAY_URL} ({type(exc).__name__}).")
            print("  Suba a stack com `make up` e tente de novo.")
            sys.exit(1)
        print(f"  {original}")
        try:
            canary(client)
            blue_green(client)
            shadow(client, log_path)
        finally:
            title("6. Restaurando a configuração original")
            put_config(client, **original)


if __name__ == "__main__":
    main()
