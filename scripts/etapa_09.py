"""Stage 09 walkthrough: synthetic traffic + data drift report with Evidently.

Assumes the whole stack is up (`make up`): the gateway on GATEWAY_URL (default
http://localhost:8000) in front of rag-v1 and rag-v2, writing its JSONL log to
Settings.gateway_log_path (default runtime/logs/requests.jsonl, mounted from runtime/).

1. Sends reference traffic: questions about the indexed docs (tag `reference`).
2. Sends drift traffic: questions about tools outside the corpus (tag `current`).
3. Builds the Evidently report comparing both windows and prints the summary.

Every question costs one LLM call. Set TRAFFIC_N to change the per-window volume.
Output is in PT-BR for the class.
"""

import os
import sys
from pathlib import Path

import httpx

from llmops_recap.config import Settings
from llmops_recap.monitoring.drift import build_drift_report
from llmops_recap.monitoring.traffic import send_traffic

GATEWAY_URL = os.environ.get("GATEWAY_URL", "http://localhost:8000").rstrip("/")
N = int(os.environ.get("TRAFFIC_N", "40"))
REFERENCE_QUESTIONS = Path("data/traffic/reference_questions.jsonl")
DRIFT_QUESTIONS = Path("data/traffic/drift_questions.jsonl")
REPORT = Path("reports/drift.html")


def title(text: str) -> None:
    print(f"\n=== {text} ===")


def main() -> None:
    log_path = Path(Settings().gateway_log_path)
    try:
        httpx.get(f"{GATEWAY_URL}/health", timeout=10).raise_for_status()
    except httpx.HTTPError as exc:
        print(f"Gateway inacessível em {GATEWAY_URL} ({type(exc).__name__}).")
        print("Suba a stack com `make up` e tente de novo.")
        sys.exit(1)

    title(f"1. Tráfego de referência: {N} perguntas sobre a documentação indexada")
    print("  É o 'normal' do sistema: perguntas que o RAG sabe responder.")
    send_traffic(GATEWAY_URL, REFERENCE_QUESTIONS, n=N, tag="reference")

    title(f"2. Tráfego com drift: {N} perguntas fora do corpus")
    print("  Terraform, Spark, LangChain, Airflow, Kafka, dbt... nada disso foi indexado.")
    send_traffic(GATEWAY_URL, DRIFT_QUESTIONS, n=N, tag="current")

    title("3. Relatório de drift com o Evidently")
    print(f"  Lendo o log do gateway: {log_path}")
    try:
        summary = build_drift_report(log_path, REPORT)
    except (FileNotFoundError, ValueError) as exc:
        print(f"  Erro: {exc}")
        print("  Confira GATEWAY_LOG_PATH e o volume runtime/ do compose.")
        sys.exit(1)

    status = "DRIFT DETECTADO" if summary.drift_detected else "nenhum drift detectado"
    print(f"  Resultado: {status}")
    print(f"  Colunas com drift: {', '.join(summary.drifted_columns) or '-'}")
    print("  Esperado: top_score cai (o retrieval não acha nada parecido) e a distribuição")
    print("  de topic muda; question_len e latency_ms podem ou não variar.")
    print(f"\n  Abra o relatório no navegador: {summary.report_path.resolve()}")
    print("  Observação: o log acumula execuções anteriores com as mesmas tags.")


if __name__ == "__main__":
    main()
