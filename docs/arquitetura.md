# Arquitetura

Um pacote Python (`src/llmops_recap/`) com um módulo por responsabilidade, empacotado
numa única imagem Docker (`docker/app.Dockerfile`) que roda em papéis diferentes: RAG v1,
RAG v2, gateway, servidor MCP e os jobs de bootstrap. A orquestração local é o
`compose.yaml` (núcleo, só CPU) mais o `compose.gpu.yaml` (vLLM e embeddings em CUDA).

## Serviços

```mermaid
flowchart TB
    subgraph host["Host (seu terminal)"]
        make["comandos das etapas<br/>(dvc, feast, curl, uv run ...)"]
        data[("data/ (DVC)<br/>corpus, índice, golden set")]
    end

    subgraph infra["Infra"]
        qdrant[("Qdrant :6333<br/>coleção mlops_docs")]
        mlflow[("MLflow :5000<br/>runs, Model Registry,<br/>Prompt Registry")]
        prefect["Prefect :4200<br/>flow runs"]
        minio[("MinIO :9000 / :9001<br/>remote DVC minio")]
    end

    subgraph app["Aplicação (imagem llmops-recap-app)"]
        bootstrap["bootstrap (one-shot)<br/>index v1 + train"]
        rag1["rag-v1 :8101"]
        rag2["rag-v2 :8102"]
        gateway["gateway :8000<br/>/ask · /admin/config · /v1/chat/completions"]
        mcp["mcp :8765/mcp<br/>6 tools"]
    end

    subgraph gpu["Só com GPU (compose.gpu.yaml)"]
        vllm["vLLM :8001<br/>Qwen2.5-7B-Instruct-AWQ"]
    end

    webui["Open WebUI :3000"]
    cloud["OpenAI / Gemini"]

    data -. "montado read-only" .-> bootstrap & rag1 & rag2 & mcp
    bootstrap --> qdrant & mlflow & prefect
    rag1 & rag2 --> qdrant
    rag1 & rag2 -- "classificador @champion,<br/>prompts rag-v1 / rag-v2" --> mlflow
    rag1 & rag2 --> cloud
    rag1 & rag2 -.-> vllm
    gateway --> rag1 & rag2
    gateway -- "runtime/logs/requests.jsonl" --> host
    mcp --> gateway & qdrant & mlflow
    webui -- "modelo mlops-rag" --> gateway
    webui -- "tools llmops_*" --> mcp
    webui --> cloud
    webui -.-> vllm
    make --> gateway & mlflow & prefect & qdrant & mcp
```

| Serviço | Porta | O que faz | Código |
|---|---|---|---|
| `qdrant` | 6333 | Banco vetorial com os chunks e seus embeddings (BGE-M3, dimensão 1024) | `src/llmops_recap/index/store.py` |
| `mlflow` | 5000 | Tracking (experimentos `topic-classifier` e `rag-eval`), Model Registry e Prompt Registry | `src/llmops_recap/tracking/registry.py` |
| `prefect` | 4200 | Servidor e UI dos flows de indexação, treino e avaliação | `src/llmops_recap/pipelines/flows.py` |
| `minio` | 9000/9001 | S3 local: remote `minio` do DVC, para praticar `dvc push` | `.dvc/config` |
| `bootstrap` | — | Roda uma vez no `make up`: indexa o corpus v1 e treina/registra o classificador e os prompts | `compose.yaml` |
| `rag-v1`, `rag-v2` | 8101, 8102 | O RAG; as variantes diferem só pelo prompt | `src/llmops_recap/rag/service.py` |
| `gateway` | 8000 | Roteia entre v1 e v2 (canary, blue-green, shadow), loga cada chamada e expõe API compatível com a OpenAI | `src/llmops_recap/gateway/app.py` |
| `mcp` | 8765 | Servidor MCP (FastMCP, streamable HTTP) com tools sobre RAG, Qdrant, MLflow e gateway | `src/llmops_recap/mcp_server/server.py` |
| `open-webui` | 3000 | Chat: fala com o gateway (modelo `mlops-rag`), com os providers e com as tools MCP | `compose.yaml` |
| `vllm` | 8001 | Serve o Qwen2.5-7B-Instruct-AWQ com API OpenAI e tool calling | `compose.gpu.yaml` |

## Fluxo de dados

```mermaid
flowchart LR
    raw["data/corpus/raw/v1, v2<br/>(DVC)"] --> chunk["chunking<br/>ingest/chunking.py"]
    chunk --> gx{"validação<br/>Great Expectations"}
    gx -- "reprovado" --> fail["flow FAILED"]
    gx -- "aprovado" --> feast["features por chunk<br/>Feast (tamanho, frescor,<br/>qualidade da fonte)"]
    feast --> emb["embeddings BGE-M3<br/>(pré-calculados p/ v1)"]
    emb --> qd[("Qdrant")]

    topics["topic_train.jsonl<br/>627 perguntas PT-BR"] --> clf["classificador<br/>TF-IDF + LogReg"]
    clf --> shap["SHAP + fairness gap"]
    clf --> reg[("MLflow Registry<br/>topic-classifier@champion")]
    prompts["rag/prompts.py"] --> preg[("Prompt Registry<br/>rag-system@rag-v1 / rag-v2")]

    q(["pergunta"]) --> gw["gateway"]
    gw --> rag["RAG v1 / v2"]
    reg --> rag
    preg --> rag
    qd --> rag
    feast -. "rerank" .-> rag
    rag --> llm["LLM"]
    rag --> gw --> log["runtime/logs/<br/>requests.jsonl"]
    log --> drift["Evidently<br/>reports/drift.html"]

    golden["golden_set.jsonl<br/>48 perguntas"] --> eval["avaliação<br/>hit@k + judge"]
    rag -.-> eval
    eval --> mlf[("MLflow rag-eval")]
    eval --> metrics["reports/metrics_v*.json"]
    metrics --> cml["CI: cml_report.py<br/>comentário no PR"]
```

### Dentro de uma pergunta

1. **Classificação de tópico** (`src/llmops_recap/classifier/train.py`): o classificador
   champion do Registry prevê um dos 13 tópicos. Se a probabilidade for ≥ 0,6, a busca é
   filtrada por esse tópico; se o filtro não achar nada, a busca é refeita sem filtro.
2. **Busca vetorial** (`src/llmops_recap/index/store.py`): BGE-M3 gera o embedding da
   pergunta e o Qdrant devolve 15 candidatos (3 × k).
3. **Reranking** (`src/llmops_recap/features/store.py`): as features online do Feast
   ajustam o score
   `score' = score × (1 + 0,1 × source_quality) × (1 − min(freshness_days, 365) / 3650)`
   e ficam os 5 melhores. Sem feature store, o rerank é pulado.
4. **Geração** (`src/llmops_recap/rag/pipeline.py`): o prompt da variante (Prompt Registry,
   com o fallback local de `src/llmops_recap/rag/prompts.py`) recebe as passagens numeradas
   e o LLM responde.
5. **Log** (`src/llmops_recap/gateway/app.py`): o gateway grava uma linha JSON por chamada:
   `ts, variant, is_shadow, question_len, topic, topic_proba, top_score, latency_ms, status,
   traffic_tag, error`.

Peças que faltam degradam em vez de quebrar: sem MLflow, sem filtro de tópico e com o
prompt local; sem Feast, sem rerank; sem chave de API, HTTP 503 com mensagem clara.

### LLM

Um único client `openai.OpenAI` (`src/llmops_recap/llm.py`) fala com os três providers,
escolhidos por `LLM_PROVIDER`. O padrão da aula (o valor do `.env.example`) é `vllm`, na
máquina com RTX 4090 e `make up-gpu`; `openai` e `gemini` são a alternativa sem GPU, com
`make up` e chave:

| `LLM_PROVIDER` | Endpoint | Modelo padrão |
|---|---|---|
| `vllm` (padrão, RTX 4090) | `http://localhost:8001/v1` no host, `http://vllm:8000/v1` nos containers | `Qwen/Qwen2.5-7B-Instruct-AWQ` |
| `openai` (alternativa) | API da OpenAI | `gpt-4.1-mini` |
| `gemini` (alternativa) | endpoint compatível com OpenAI do Gemini | `gemini-2.5-flash` |

`LLM_MODEL` e `JUDGE_MODEL` no `.env` sobrescrevem os modelos padrão
(`src/llmops_recap/config.py`); o juiz da avaliação usa sempre o mesmo `LLM_PROVIDER`. Os
containers `rag-v1` e `rag-v2` leem o `LLM_PROVIDER` do `.env` quando são criados; com GPU, a
variável `RAG_V2_LLM_PROVIDER` (só no `compose.gpu.yaml`) troca o provider apenas da v2. Os
comandos que rodam no host (avaliação da etapa 04) leem o `.env` a cada execução. O CI não
tem GPU e escolhe `openai` ou `gemini` pelos secrets; o cluster kind do bônus também não
tem vLLM e precisa de um provider de nuvem.

### CI

`.github/workflows/ci.yml` roda em todo PR: job `test` (ruff + pytest sem serviços) e job
`eval` (baixa índice e golden set do remote DVC, avalia v1 e v2 com Qdrant em memória e
MLflow em SQLite, compara com `reports/baseline_metrics.json` via `scripts/cml_report.py` e
comenta no PR com CML). Detalhes na [etapa 10](etapas/10-cicd-github-actions-cml.md).

### Kubernetes (bônus)

O mesmo RAG v1/v2 num cluster kind, com o canary feito pelo ingress-nginx em vez do
gateway: [k8s/README.md](../k8s/README.md) e [bônus](etapas/bonus-kubernetes.md).
