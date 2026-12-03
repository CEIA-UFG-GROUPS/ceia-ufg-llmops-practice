# Etapa 11 — Grand finale: MCP + Open WebUI

[← Anterior](10-cicd-github-actions-cml.md) · [Índice](../../README.md#etapas-da-aula) · [Bônus →](bonus-kubernetes.md)

## Tema(s) do grupo

MCP (Model Context Protocol) — e, por tabela, todos os anteriores.

## Conceito em 3 parágrafos

Um LLM sozinho só gera texto. Para **agir** (consultar um banco, mudar uma configuração,
buscar um documento), ele precisa de **ferramentas**. Na etapa 07 vimos o *tool calling*:
o modelo devolve "chame `set_gateway_config` com estes argumentos" e alguém executa. O
**MCP** padroniza esse "alguém": um **servidor MCP** publica ferramentas (nome, descrição,
esquema dos parâmetros) e qualquer **cliente MCP** (Open WebUI, Claude Desktop, uma IDE)
pode descobri-las e chamá-las, sem integração sob medida para cada par aplicativo-modelo.

Nosso servidor (FastMCP, transporte *streamable HTTP* em http://localhost:8765/mcp) expõe
**6 tools** que amarram a aula inteira: `ask` (pergunta ao RAG, via gateway),
`search_docs` (busca semântica no Qdrant, sem LLM), `list_runs` (runs do MLflow),
`get_model_version` (a versão por trás de um alias, como `champion`),
`get_gateway_config` e `set_gateway_config` (a configuração de deploy da etapa 08). A
**docstring** de cada tool é o que o LLM lê para decidir quando usá-la: em MCP, documentação
é interface.

O **Open WebUI** é o cliente: um chat que já vem conectado ao gateway (o modelo
`mlops-rag`, que é o próprio RAG), aos providers de nuvem e ao nosso servidor MCP. Para usar
tools, escolha um **modelo do provider** (com GPU, o Qwen do vLLM; sem GPU, `gpt-4.1-mini`
ou `gemini-2.5-flash`), não o `mlops-rag`: o RAG responde perguntas, mas não chama
ferramentas. E
como toda ação passa pela mesma validação do gateway, pedir "150% de canary" pelo chat dá
erro e nada muda. O LLM ganha poder, mas dentro dos limites que o sistema impõe.

## Comandos (na mão)

Pré-requisito: a stack no ar, MCP em http://localhost:8765/mcp e Open WebUI em
http://localhost:3000.

**Qual LLM responde aqui.** Há dois LLMs em jogo. O modelo `mlops-rag` é o RAG (gateway →
`rag-v1`/`rag-v2`), que responde com o `LLM_PROVIDER` do `.env`. O modelo que **chama as
tools** no chat é outro: um dos que o Open WebUI lista nas conexões. O `compose.gpu.yaml`
acrescenta a conexão com o vLLM; as conexões da OpenAI e do Gemini só mostram modelos se a
chave estiver no `.env`.

**Com GPU (padrão, RTX 4090):** RAG e tools no Qwen local, sem chave. No chat, escolha
`Qwen/Qwen2.5-7B-Instruct-AWQ` (é o que o vLLM lista):

```bash
make up-gpu
curl -s http://localhost:8001/v1/models
```

**Sem GPU / API externa (alternativa):** RAG e tools na nuvem. No chat, escolha
`gpt-4.1-mini` (chave `OPENAI_API_KEY`) ou `gemini-2.5-flash` (chave `GEMINI_API_KEY`):

```bash
make up
```

1. Conecte ao servidor MCP como qualquer cliente: liste as tools e chame duas delas
   (`get_gateway_config` e `get_model_version`). Não chama o LLM.

   ```bash
   uv run python scripts/etapa_11.py
   ```

   Observe: as 6 tools com seus parâmetros, por exemplo
   `set_gateway_config(mode, canary_weight, active)` e `search_docs(query, k, topic)`.

2. O lado do Open WebUI que fala com o RAG: o gateway imita a API da OpenAI.

   ```bash
   curl -s localhost:8000/v1/models
   curl -s localhost:8000/v1/chat/completions -H "Content-Type: application/json" \
     -d '{"model": "mlops-rag", "messages": [{"role": "user", "content": "O que é DVC?"}]}'
   ```

   Observe: o modelo `mlops-rag` e uma resposta no formato `chat.completion`, com a
   `variant` que respondeu e as fontes numeradas no fim do texto.

3. No Open WebUI (http://localhost:3000, sem login):
   1. escolha um modelo do provider, não o `mlops-rag`: com GPU (padrão),
      `Qwen/Qwen2.5-7B-Instruct-AWQ`; sem GPU (alternativa), `gpt-4.1-mini` ou
      `gemini-2.5-flash`;
   2. no campo de mensagem, ative o servidor de ferramentas **LLMOps Recap** (as tools
      aparecem como `llmops_ask`, `llmops_set_gateway_config` etc.);
   3. recomendado: em Controles do chat → Parâmetros avançados, **Function Calling: Native**;
   4. envie "Coloque 50% de canary e me diga qual a versão champion do classificador";
   5. veja o modelo chamar `set_gateway_config` e `get_model_version` e responder.

4. Confira o efeito real da tool no gateway:

   ```bash
   curl -s localhost:8000/admin/config
   ```

   Observe: `canary_weight` 50. Depois peça no chat "coloque 150% de canary": a tool devolve
   erro e este mesmo `curl` mostra que nada mudou.

**Atalho / plano B:** roda o passo 1.

```bash
make etapa-11
```

## O que observar

- No passo 1, `get_gateway_config` devolvendo a configuração atual e `get_model_version`
  com a versão `champion` do `topic-classifier`.
- No chat, a chamada das tools aparece na conversa antes da resposta do modelo.
- Bônus: troque para o modelo `mlops-rag` e pergunte "O que é DVC?": a resposta vem do RAG,
  com as fontes numeradas (é o mesmo `POST /v1/chat/completions` do passo 2).

## Onde está no código

- `src/llmops_recap/mcp_server/server.py`: as 6 tools, suas docstrings e o tratamento de
  erro (nenhuma exceção escapa de uma tool; vira mensagem para o LLM).
- `compose.yaml`: o serviço `mcp` e, no `open-webui`, as variáveis
  `OPENAI_API_BASE_URLS` (gateway + providers) e `TOOL_SERVER_CONNECTIONS` (o servidor MCP,
  com id `llmops`, que dá o prefixo das tools).
- `src/llmops_recap/gateway/app.py`: `/v1/models` e `/v1/chat/completions`, o lado
  compatível com OpenAI que o Open WebUI usa para o `mlops-rag`.
- `tests/mcp_server/test_server.py`.
- `scripts/etapa_11.py`: o roteiro desta etapa.

## Pergunta para pensar

Demos a um LLM a ferramenta de mudar o roteamento de produção. Que garantias existem hoje
(validação do schema, faixa 0–100) e quais faltam (autenticação, confirmação humana,
auditoria de quem pediu, limite de mudanças por hora)? Onde você colocaria cada uma: no
servidor MCP, no gateway ou no cliente?

## Para ir além

- Conecte outro cliente MCP (Claude Desktop, VS Code, Cursor) a http://localhost:8765/mcp.
- Fale MCP "na unha": o protocolo é JSON-RPC sobre HTTP. O `initialize` devolve um
  `mcp-session-id`, que vai nas chamadas seguintes:

  ```bash
  H=(-H "Content-Type: application/json" -H "Accept: application/json, text/event-stream")
  SID=$(curl -s -D - -o /dev/null "${H[@]}" localhost:8765/mcp \
    -d '{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "curl", "version": "0"}}}' \
    | grep -i '^mcp-session-id' | cut -d' ' -f2 | tr -d '\r')
  curl -s "${H[@]}" -H "Mcp-Session-Id: $SID" localhost:8765/mcp \
    -d '{"jsonrpc": "2.0", "method": "notifications/initialized"}'
  curl -s "${H[@]}" -H "Mcp-Session-Id: $SID" localhost:8765/mcp \
    -d '{"jsonrpc": "2.0", "id": 2, "method": "tools/list"}'
  ```

  A resposta do `tools/list` vem como evento SSE (`event: message` / `data: {...}`), com o
  nome, a descrição e o `inputSchema` de cada uma das 6 tools.
- Peça no chat "liste os últimos runs de avaliação e compare v1 e v2" (`list_runs`) ou
  "busque na documentação como o DVC usa remotes" (`search_docs`).
- Escreva uma tool nova em `src/llmops_recap/mcp_server/server.py` (por exemplo, devolver o
  resumo do último relatório de drift) e recrie o serviço com o mesmo `-f` com que a stack
  subiu. Com GPU (padrão):

  ```bash
  docker compose -f compose.yaml -f compose.gpu.yaml up -d --build mcp
  ```

  Sem GPU (alternativa):

  ```bash
  docker compose -f compose.yaml up -d --build mcp
  ```
