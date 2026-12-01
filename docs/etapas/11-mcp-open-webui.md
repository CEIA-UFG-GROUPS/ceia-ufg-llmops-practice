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
tools, escolha um **modelo do provider** (`gpt-4.1-mini`, `gemini-2.5-flash` ou, com GPU, o
Qwen do vLLM), não o `mlops-rag`: o RAG responde perguntas, mas não chama ferramentas. E
como toda ação passa pela mesma validação do gateway, pedir "150% de canary" pelo chat dá
erro e nada muda. O LLM ganha poder, mas dentro dos limites que o sistema impõe.

## Comando

```bash
make etapa-11
```

Roda `scripts/etapa_11.py`: conecta ao servidor MCP como qualquer cliente, lista as tools,
chama duas delas e imprime o passo a passo do Open WebUI. Não chama o LLM.

## O que observar

- **Seção 1**: as 6 tools com seus parâmetros, por exemplo
  `set_gateway_config(mode, canary_weight, active)` e `search_docs(query, k, topic)`.
- **Seção 2**: `get_gateway_config` devolvendo a configuração atual.
- **Seção 3**: `get_model_version` com a versão `champion` do `topic-classifier`.
- **Seção 4**, no Open WebUI (http://localhost:3000, sem login):
  1. escolha um modelo do provider;
  2. no campo de mensagem, ative o servidor de ferramentas **LLMOps Recap** (as tools
     aparecem como `llmops_ask`, `llmops_set_gateway_config` etc.);
  3. recomendado: em Controles do chat → Parâmetros avançados, **Function Calling: Native**;
  4. envie "Coloque 50% de canary e me diga qual a versão champion do classificador";
  5. veja o modelo chamar `set_gateway_config` e `get_model_version` e responder;
  6. confira o efeito real: `curl localhost:8000/admin/config` mostra `canary_weight` 50;
  7. peça "coloque 150% de canary": a tool devolve erro e a configuração não muda.
- Bônus: troque para o modelo `mlops-rag` e pergunte "O que é DVC?": a resposta vem do RAG,
  com as fontes numeradas.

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
- Peça no chat "liste os últimos runs de avaliação e compare v1 e v2" (`list_runs`) ou
  "busque na documentação como o DVC usa remotes" (`search_docs`).
- Escreva uma tool nova em `src/llmops_recap/mcp_server/server.py` (por exemplo, devolver o
  resumo do último relatório de drift) e recrie o serviço: `docker compose up -d --build mcp`.
