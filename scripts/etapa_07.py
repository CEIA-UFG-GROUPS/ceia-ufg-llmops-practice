"""Stage 07 walkthrough: serving a heavy model with vLLM.

1. `nvidia-smi`: the GPU and how much memory vLLM reserved (--gpu-memory-utilization 0.6).
2. `GET /v1/models` on vLLM: the OpenAI-compatible API lists the served model.
3. One chat completion with tool calling (`--enable-auto-tool-choice
   --tool-call-parser hermes`): the model answers with a structured tool call
   instead of text.

Assumes `make up-gpu` (vLLM on VLLM_BASE_URL from .env, default http://localhost:8001/v1).
Without an NVIDIA GPU it only prints a notice: watch the instructor's screen.
Output is in PT-BR for the class.
"""

import json
import shutil
import subprocess
import sys
import time

from llmops_recap.config import DEFAULT_MODELS, Settings

MODEL = DEFAULT_MODELS["vllm"]
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "set_gateway_config",
            "description": "Change the deploy gateway routing (canary weight for RAG v2).",
            "parameters": {
                "type": "object",
                "properties": {
                    "mode": {"type": "string", "enum": ["canary", "blue_green", "shadow"]},
                    "canary_weight": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 100,
                        "description": "Percentage of requests sent to v2.",
                    },
                },
                "required": ["mode"],
            },
        },
    }
]
QUESTION = "Coloque o gateway em canary mandando 30% do tráfego para a v2."


def title(text: str) -> None:
    print(f"\n=== {text} ===")


def gpu_report() -> bool:
    if shutil.which("nvidia-smi") is None:
        return False
    proc = subprocess.run(["nvidia-smi"], capture_output=True, text=True, errors="replace")
    if proc.returncode != 0:
        return False
    print(proc.stdout)
    return True


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

    title("1. A GPU (nvidia-smi)")
    if not gpu_report():
        print(
            "Nenhuma GPU NVIDIA nesta máquina: a etapa 07 é para assistir no monitor.\n"
            "O instrutor vai mostrar o vLLM servindo o Qwen2.5-7B-Instruct-AWQ na RTX 4090.\n"
            "Ideia central: o vLLM expõe a MESMA API da OpenAI, então trocar de provider é\n"
            "só mudar LLM_PROVIDER=vllm no .env (o client do projeto não muda)."
        )
        return 0
    print("Repare na memória usada: o vLLM reserva ~60% da VRAM (pesos + KV cache).")

    import openai

    settings = Settings()
    base_url = settings.vllm_base_url
    client = openai.OpenAI(api_key="EMPTY", base_url=base_url, timeout=120, max_retries=0)

    title(f"2. Modelos servidos ({base_url}/models)")
    try:
        models = client.models.list()
    except openai.APIConnectionError:
        print(
            f"O vLLM não respondeu em {base_url}. Suba a stack com `make up-gpu` e aguarde o\n"
            "healthcheck (o primeiro start baixa ~5,5 GB de pesos): docker compose ps vllm"
        )
        return 1
    for model in models.data:
        print(f"  - {model.id} (max_model_len={getattr(model, 'max_model_len', '?')})")

    title("3. Tool calling")
    print(f"Pergunta: {QUESTION}")
    print(f"Ferramenta oferecida: {TOOLS[0]['function']['name']}(mode, canary_weight)")
    started = time.perf_counter()
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": QUESTION}],
        tools=TOOLS,
        tool_choice="auto",
        temperature=0,
    )
    elapsed = time.perf_counter() - started
    message = response.choices[0].message
    if message.tool_calls:
        for call in message.tool_calls:
            args = json.loads(call.function.arguments or "{}")
            print(f"  O modelo pediu: {call.function.name}({json.dumps(args, ensure_ascii=False)})")
        print("  (Quem executa a ferramenta é o cliente; na etapa 11 isso vira uma tool MCP.)")
    else:
        print(f"  O modelo respondeu em texto: {message.content}")
    usage = response.usage
    if usage:
        print(
            f"  {usage.prompt_tokens} tokens de entrada, {usage.completion_tokens} de saída, "
            f"{elapsed:.1f} s."
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
