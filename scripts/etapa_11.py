"""Stage 11 walkthrough (grand finale): MCP server + Open WebUI.

Assumes the whole stack is up (`make up`): the MCP server on MCP_URL (default
http://localhost:8765/mcp), in front of the gateway, Qdrant and MLflow. Uses the FastMCP
client over streamable HTTP, like any MCP host (Open WebUI, Claude Desktop, an IDE):
lists the tools, calls `get_gateway_config` and `get_model_version`, then prints the
step by step to drive the same tools from the Open WebUI chat.

No LLM call is made here. Output is in PT-BR for the class.
"""

import asyncio
import json
import os
import sys

from fastmcp import Client

MCP_URL = os.environ.get("MCP_URL", "http://localhost:8765/mcp")
OPEN_WEBUI_URL = "http://localhost:3000"
PROMPT = "Coloque 50% de canary e me diga qual a versão champion do classificador"


def title(text: str) -> None:
    print(f"\n=== {text} ===")


def first_line(text: str | None) -> str:
    return (text or "").strip().splitlines()[0] if text else ""


async def call(client: Client, name: str, args: dict) -> None:
    print(f"  -> {name}({json.dumps(args, ensure_ascii=False)})")
    result = await client.call_tool(name, args, raise_on_error=False)
    if result.is_error:
        print(f"  Erro da tool: {result.content[0].text}")
        return
    payload = result.structured_content if result.structured_content is not None else result.data
    print("  " + json.dumps(payload, ensure_ascii=False, indent=2).replace("\n", "\n  "))


async def walkthrough() -> None:
    async with Client(MCP_URL) as client:
        title(f"1. Tools expostas pelo servidor MCP ({MCP_URL})")
        tools = await client.list_tools()
        for tool in tools:
            params = ", ".join((tool.input_schema or {}).get("properties", {})) or "-"
            print(f"  - {tool.name}({params}): {first_line(tool.description)}")
        print("  A docstring de cada tool é o que o LLM lê para decidir quando e como chamá-la.")

        title("2. Configuração atual do gateway (get_gateway_config)")
        await call(client, "get_gateway_config", {})

        title("3. Versão champion do classificador no MLflow (get_model_version)")
        await call(client, "get_model_version", {})


def open_webui_steps() -> None:
    title("4. Agora pelo chat: Open WebUI + tools MCP")
    steps = [
        f"Abra {OPEN_WEBUI_URL} (sem login nesta aula).",
        "Escolha um modelo do provider (ex.: gpt-4.1-mini ou gemini-2.5-flash; com GPU, "
        "o Qwen do vLLM). O modelo `mlops-rag` é o próprio RAG e não chama tools.",
        "No campo de mensagem, clique no ícone de ferramentas (+ / chave inglesa) e ative "
        "o servidor 'LLMOps Recap' (as tools aparecem como llmops_<nome>).",
        "Opcional, mas recomendado: em Controles do chat > Parâmetros avançados, coloque "
        "'Function Calling' em 'Native' para o modelo usar tool calling nativo.",
        f'Envie o prompt: "{PROMPT}"',
        "Observe o modelo chamar set_gateway_config (canary_weight=50) e "
        "get_model_version, e responder com a versão champion.",
        "Confira o efeito real: rode `curl localhost:8000/admin/config` (canary_weight 50) "
        "ou `make etapa-11` de novo.",
        "Teste a validação: peça 'coloque 150% de canary'. A tool devolve erro e a "
        "configuração do gateway não muda.",
    ]
    for i, step in enumerate(steps, 1):
        print(f"  {i}. {step}")


def main() -> None:
    try:
        asyncio.run(walkthrough())
    except Exception as exc:  # noqa: BLE001 - connection errors come in several types
        print(f"  Servidor MCP inacessível em {MCP_URL} ({type(exc).__name__}: {exc}).")
        print("  Suba a stack com `make up` (serviço `mcp`) e tente de novo.")
        sys.exit(1)
    open_webui_steps()


if __name__ == "__main__":
    main()
