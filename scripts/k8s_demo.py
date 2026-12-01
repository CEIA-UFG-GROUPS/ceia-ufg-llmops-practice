"""Kubernetes bonus: canary split by ingress-nginx, measured from the client side.

Sends N questions (default 50) to the cluster's ingress (`make k8s-up`, default
http://localhost:8080/ask) and counts the `variant` field of each JSON answer. With
`make k8s-canary WEIGHT=30`, about 30% should come from rag-v2.

Every question costs one LLM call. Output is in PT-BR for the class.

  uv run python scripts/k8s_demo.py [-n 50] [--url http://localhost:8080]
"""

import argparse
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import httpx

DEFAULT_URL = os.environ.get("K8S_INGRESS_URL", "http://localhost:8080")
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
    "O que é um Ingress no Kubernetes?",
]


def ask(client: httpx.Client, question: str) -> str:
    """Variant that answered (`v1`/`v2`), or `erro HTTP <status>` / `erro <exception>`."""
    try:
        r = client.post("/ask", json={"question": question})
    except httpx.HTTPError as exc:
        return f"erro {type(exc).__name__}"
    if r.status_code != 200:
        return f"erro HTTP {r.status_code}"
    return str(r.json().get("variant", "?"))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-n", type=int, default=50, help="Número de perguntas (padrão: 50).")
    parser.add_argument("--url", default=DEFAULT_URL, help="URL do ingress do cluster kind.")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)

    url = args.url.rstrip("/")
    with httpx.Client(base_url=url, timeout=180) as client:
        try:
            client.get("/health").raise_for_status()
        except httpx.HTTPError as exc:
            print(f"Ingress inacessível em {url} ({type(exc).__name__}).")
            print("Suba o cluster com `make k8s-up` e tente de novo.")
            sys.exit(1)

        print(f"Enviando {args.n} perguntas para {url}/ask ({args.workers} em paralelo)...")
        questions = [QUESTIONS[i % len(QUESTIONS)] for i in range(args.n)]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            counts = Counter(pool.map(lambda q: ask(client, q), questions))

    total = sum(counts.values())
    print("\nDistribuição das respostas por variante (campo `variant`):")
    for variant in ["v1", "v2", *sorted(k for k in counts if k not in ("v1", "v2"))]:
        n = counts.get(variant, 0)
        pct = 100 * n / total if total else 0
        print(f"  {variant:<14} {n:>3}/{total}  {pct:5.1f}%  {'#' * n}")
    print("\nO peso vem da anotação nginx.ingress.kubernetes.io/canary-weight do Ingress")
    print("rag-canary; mude com `make k8s-canary WEIGHT=<0-100>` e rode de novo.")


if __name__ == "__main__":
    main()
