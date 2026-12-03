# Etapa 07 — Servindo modelos pesados (vLLM)

[← Anterior](06-explicabilidade-fairness-shap.md) · [Índice](../../README.md#etapas-da-aula) · [Próxima →](08-estrategias-deploy-gateway.md)

## Tema(s) do grupo

Serving de modelos pesados (vLLM).

> **Sem GPU NVIDIA?** Esta etapa é para **assistir** na tela do monitor. O script detecta a
> falta de GPU, explica o que seria mostrado e sai sem erro.

## Conceito em 3 parágrafos

Servir um LLM de 7 bilhões de parâmetros não é como servir um modelo sklearn. O gargalo é
a **memória da GPU**: os pesos (aqui ~5,5 GB, graças à quantização **AWQ** de 4 bits) e o
**KV cache**, a memória que guarda a atenção de cada sequência em andamento. Quanto mais
KV cache, mais requisições simultâneas e contextos mais longos. Um servidor ingênuo
desperdiça essa memória e atende uma requisição por vez.

O **vLLM** resolve isso com *PagedAttention* (o KV cache é alocado em páginas, como memória
virtual, sem desperdício) e *continuous batching* (requisições entram e saem do lote a cada
passo de geração, em vez de esperar o lote inteiro terminar). O resultado é muito mais
throughput na mesma GPU. Na nossa stack ele reserva 60% da VRAM da 4090
(`--gpu-memory-utilization=0.6`), deixando espaço para o BGE-M3 em CUDA.

O ponto de LLMOps: o vLLM expõe a **mesma API da OpenAI** (`/v1/models`,
`/v1/chat/completions`), inclusive **tool calling** (o modelo devolve uma chamada de função
estruturada em vez de texto). Para o resto do sistema, trocar a OpenAI por um modelo local
é mudar `LLM_PROVIDER=vllm` no `.env`. Custo, privacidade e latência viram uma decisão de
configuração, não de reescrita.

## Comandos (na mão)

Pré-requisito: `make up-gpu` (o vLLM sobe em `http://localhost:8001/v1`, API da OpenAI).

1. A GPU e quanto o vLLM reservou dela:

   ```bash
   nvidia-smi
   ```

2. Os modelos servidos, pela mesma rota da API da OpenAI:

   ```bash
   curl -s http://localhost:8001/v1/models
   ```

   Observe: `Qwen/Qwen2.5-7B-Instruct-AWQ` com `max_model_len` 8192.

3. Uma conversa comum, com `curl` puro (nenhum SDK):

   ```bash
   curl -s http://localhost:8001/v1/chat/completions -H "Content-Type: application/json" \
     -d '{"model": "Qwen/Qwen2.5-7B-Instruct-AWQ", "messages": [{"role": "user", "content": "O que é KV cache? Uma frase."}], "max_tokens": 80}'
   ```

   Observe: `choices[0].message.content` e o bloco `usage` com os tokens de entrada e saída.

4. Tool calling: o modelo devolve uma chamada de função em vez de texto.

   ```bash
   uv run python scripts/etapa_07.py
   ```

   O script repete os passos 1 e 2 e oferece a ferramenta `set_gateway_config` ao modelo.

**Atalho / plano B:** `make etapa-07` roda o passo 4. Sem GPU, o script avisa e sai: assista
na tela do monitor.

## O que observar

- Passo 1: a saída do `nvidia-smi`, com o processo do vLLM ocupando ~60% da memória da
  RTX 4090 (pesos + KV cache pré-alocado).
- Passo 2: `GET /v1/models` listando `Qwen/Qwen2.5-7B-Instruct-AWQ` com
  `max_model_len=8192`.
- Passo 4 (seção 3 do script): tool calling. A pergunta "Coloque o gateway em canary mandando 30% do
  tráfego para a v2." com a ferramenta `set_gateway_config` oferecida; o esperado é a linha
  `O modelo pediu: set_gateway_config({"mode": "canary", "canary_weight": 30})` em vez de
  um texto (a ferramenta não é executada: quem executa é o cliente). Os tokens
  de entrada/saída e o tempo aparecem no fim.
- Guarde essa ideia: na etapa 11 essa mesma ferramenta vira uma tool MCP de verdade.

## Onde está no código

- `compose.gpu.yaml`: o serviço `vllm` (imagem `vllm/vllm-openai:v0.32.0-cu129`, que exige
  driver NVIDIA ≥ 575) e as flags `--enable-auto-tool-choice --tool-call-parser=hermes`.
- `src/llmops_recap/llm.py`: o client único (para o vLLM, `api_key="EMPTY"`).
- `src/llmops_recap/config.py`: o modelo padrão de cada provider.
- `scripts/etapa_07.py`: o roteiro desta etapa.

## Pergunta para pensar

Com 24 GB de VRAM, você reservaria mais memória para o KV cache (mais usuários simultâneos)
ou usaria um modelo maior com menos quantização (respostas melhores)? Que métrica de
produção decidiria isso?

## Para ir além

- Ponha só a v2 do RAG no modelo local e mantenha a v1 na nuvem:
  `RAG_V2_LLM_PROVIDER=vllm make up-gpu`. Depois compare as duas na etapa 08.
- Escolha o Qwen do vLLM no Open WebUI (http://localhost:3000) e converse direto com ele.
- Veja as métricas Prometheus do vLLM em http://localhost:8001/metrics (tokens por
  segundo, uso do KV cache, fila de requisições).
