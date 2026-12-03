# Etapa 07 — Servindo modelos pesados (vLLM)

[← Anterior](06-explicabilidade-fairness-shap.md) · [Índice](../../README.md#etapas-da-aula) · [Próxima →](08-estrategias-deploy-gateway.md)

## Tema(s) do grupo

Serving de modelos pesados (vLLM).

> **Caminho padrão: RTX 4090** (`make up-gpu`), em que todos os comandos abaixo rodam de
> verdade. **Sem GPU NVIDIA?** Esta etapa é para **assistir** na tela do monitor; no fim dos
> comandos há a alternativa que você pode rodar: a mesma chamada de chat na API externa,
> para ver que o formato é idêntico.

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

### Com GPU (padrão, RTX 4090)

Pré-requisito: a stack com vLLM (ele sobe em `http://localhost:8001/v1`, API da OpenAI). Com
o `.env` padrão (`LLM_PROVIDER=vllm`), o RAG inteiro já está respondendo com este modelo.

```bash
make up-gpu
```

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
   Ele sempre fala com o vLLM (`VLLM_BASE_URL` do `.env`), qualquer que seja o
   `LLM_PROVIDER`.

5. Se o vLLM não respondeu, veja se o serviço está `healthy` e o que o log diz (o primeiro
   start baixa ~5,5 GB de pesos):

   ```bash
   docker compose -f compose.yaml -f compose.gpu.yaml ps vllm
   docker compose -f compose.yaml -f compose.gpu.yaml logs vllm
   ```

**Atalho / plano B:** roda o passo 4.

```bash
make etapa-07
```

### Sem GPU / API externa (alternativa)

Sem GPU não há vLLM: o `scripts/etapa_07.py` (e o `make etapa-07`) detecta isso, explica o
que seria mostrado e sai sem erro. Assista os passos 1 a 4 na tela do monitor. O que dá para
rodar é o ponto de LLMOps da etapa: a **mesma** requisição do passo 3, com o mesmo corpo
JSON, mandada para o provider de nuvem. Mudam só a URL, a chave e o nome do modelo.

Com OpenAI (a chave sai do `.env` para a variável do terminal, sem aparecer na tela):

```bash
export OPENAI_API_KEY=$(grep '^OPENAI_API_KEY=' .env | cut -d= -f2-)
curl -s https://api.openai.com/v1/chat/completions -H "Content-Type: application/json" \
  -H "Authorization: Bearer $OPENAI_API_KEY" \
  -d '{"model": "gpt-4.1-mini", "messages": [{"role": "user", "content": "O que é KV cache? Uma frase."}], "max_tokens": 80}'
```

Com Gemini (endpoint compatível com a OpenAI, o mesmo que o projeto usa em
`src/llmops_recap/llm.py`):

```bash
export GEMINI_API_KEY=$(grep '^GEMINI_API_KEY=' .env | cut -d= -f2-)
curl -s https://generativelanguage.googleapis.com/v1beta/openai/chat/completions \
  -H "Content-Type: application/json" -H "Authorization: Bearer $GEMINI_API_KEY" \
  -d '{"model": "gemini-2.5-flash", "messages": [{"role": "user", "content": "O que é KV cache? Uma frase."}]}'
```

Observe: o mesmo formato `chat.completion` do vLLM (`choices[0].message.content` e
`usage`). É por isso que, no projeto, trocar de provider é só mudar `LLM_PROVIDER`.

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

- Com GPU, ponha só a v2 do RAG no modelo local e mantenha a v1 na nuvem, para o canary da
  etapa 08 comparar dois LLMs. O `.env` fica com o provider de nuvem e a chave (a v1 usa
  esse), e só a v2 é sobrescrita pela variável `RAG_V2_LLM_PROVIDER` do `compose.gpu.yaml`:

  ```dotenv
  LLM_PROVIDER=openai
  OPENAI_API_KEY=sua-chave-openai
  ```

  ```bash
  RAG_V2_LLM_PROVIDER=vllm make up-gpu
  ```

- Escolha o Qwen do vLLM no Open WebUI (http://localhost:3000) e converse direto com ele.
- Veja as métricas Prometheus do vLLM (tokens por segundo, uso do KV cache, fila de
  requisições):

  ```bash
  curl -s http://localhost:8001/metrics | grep '^vllm:'
  ```
