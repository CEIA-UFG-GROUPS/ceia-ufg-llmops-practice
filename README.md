# ceia-ufg-llmops-practice

Prática final de LLMOps do Grupo de Estudos em MLOps (CEIA/UFG).

Um único sistema, operado de ponta a ponta em 1h20: um **assistente RAG sobre a
documentação das ferramentas MLOps** que estudamos (DVC, MLflow, Prefect, Feast, Evidently,
vLLM, Kubernetes, MCP...). Cada etapa da aula liga esse sistema a um dos temas do grupo:
dados versionados e validados, feature store, pipelines, tracking, registry,
explicabilidade, serving, estratégias de deploy, monitoramento, CI/CD e, no final, o
assistente exposto por um servidor **MCP** e usado pelo **Open WebUI**.

A aula é um **tour guiado**: ninguém escreve código. Em cada etapa você roda **na mão** os
comandos das próprias ferramentas (`dvc`, `feast`, os flows do Prefect, `curl` na API do
MLflow, do vLLM e do gateway...), e o monitor explica o que aparece na tela. A
infraestrutura (subir e derrubar a stack) fica no `make`, e cada etapa ainda tem um
`make etapa-NN` como atalho para quem se perder. Cada etapa tem uma página curta em
[docs/etapas](docs/etapas/) com os comandos, para copiar na aula e revisar depois.

## Arquitetura

```mermaid
flowchart LR
    subgraph dados["Dados (DVC)"]
        corpus["corpus v1 / v2<br/>(docs Markdown)"]
        golden["golden set +<br/>perguntas rotuladas"]
    end

    subgraph pipelines["Pipelines (Prefect)"]
        idx["indexação<br/>chunk → GX → Feast → BGE-M3"]
        train["treino do classificador<br/>TF-IDF + LogReg + SHAP"]
        ev["avaliação<br/>hit@k + LLM-as-judge"]
    end

    corpus --> idx --> qdrant[(Qdrant)]
    golden --> train --> mlflow[(MLflow<br/>tracking + registry)]
    golden --> ev --> mlflow

    subgraph serving["Serving"]
        v1["RAG v1 :8101"]
        v2["RAG v2 :8102"]
        gw["Gateway :8000<br/>canary · blue-green · shadow"]
    end

    qdrant --> v1 & v2
    mlflow -- "classificador @champion<br/>prompts rag-v1 / rag-v2" --> v1 & v2
    v1 & v2 -- "LLM_PROVIDER" --> llm["OpenAI · Gemini · vLLM :8001"]
    gw --> v1 & v2
    gw -- "requests.jsonl" --> drift["Evidently<br/>relatório de drift"]

    mcp["Servidor MCP :8765"] --> gw & qdrant & mlflow
    webui["Open WebUI :3000"] --> gw & mcp
    ci["GitHub Actions + CML"] -. "PR: testes + avaliação" .-> ev
```

Detalhes de cada serviço e do fluxo de dados em [docs/arquitetura.md](docs/arquitetura.md).

## Pré-requisitos

- Linux nativo (o ambiente da aula), **sem precisar de sudo**.
- Docker Engine com **Compose v2**, usável pelo seu usuário (grupo `docker` ou Docker rootless).
- [uv](https://docs.astral.sh/uv/), que instala sem sudo e baixa o Python 3.11 sozinho:

  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```

- **Padrão da aula:** GPU NVIDIA (RTX 4090) com driver **≥ 575** e o NVIDIA Container
  Toolkit. O LLM roda localmente com vLLM (Qwen2.5-7B-Instruct-AWQ) e **nenhuma chave de
  API é necessária**.
- **Alternativa sem GPU:** uma chave de API da **OpenAI** ou do **Gemini** (o nível
  gratuito do Gemini serve).
- ~30 GB livres em disco (imagens Docker, BGE-M3, volumes; com GPU, mais ~11 GB do vLLM).

## Setup antes da aula

Faça isto **dias antes**, com internet boa. Tudo é idempotente: pode rodar de novo.

```bash
git clone <url-do-seu-fork> && cd ceia-ufg-llmops-practice
cp .env.example .env        # padrão: LLM_PROVIDER=vllm (máquina com GPU)
make setup                  # uv sync, dvc pull, imagens Docker e o modelo BGE-M3 (~2,3 GB)
make doctor                 # tem que terminar com "Tudo pronto para a aula"
```

O `.env` decide qual LLM responde. **Com GPU (padrão, RTX 4090)**, o `.env.example` já vem
pronto, sem chave:

```dotenv
LLM_PROVIDER=vllm
```

**Sem GPU / API externa (alternativa)**: troque o provider no `.env` e preencha a chave de
um dos dois:

```dotenv
LLM_PROVIDER=openai
OPENAI_API_KEY=sua-chave-openai
```

```dotenv
LLM_PROVIDER=gemini
GEMINI_API_KEY=sua-chave-gemini
```

O `make setup` (`scripts/setup.sh`) cria o `.env` se ele não existir, instala o ambiente
Python, baixa os dados versionados com DVC do remote público, baixa/constrói as imagens
(com GPU, também a do vLLM) e coloca o BGE-M3 no cache do Hugging Face que os containers
montam.

O `make doctor` (`scripts/doctor.py`) confere Docker sem sudo, portas livres, `.env`, o
provider (com vLLM, se ele responde; com OpenAI/Gemini, se a chave funciona, sem nunca
imprimi-la), GPU, dados do DVC, BGE-M3 no cache e espaço em disco. ❌ é crítico (corrija
antes da aula); ⚠️ é só aviso. Com `LLM_PROVIDER=vllm`, antes do primeiro `make up-gpu` o
vLLM ainda não existe: é um ⚠️, e some depois que a stack sobe. Sem GPU e com
`LLM_PROVIDER=vllm`, é um ❌ que pede para trocar para `openai` ou `gemini`.

No dia, **15 minutos antes**, suba a stack.

**Com GPU (padrão, RTX 4090):** vLLM + embeddings em CUDA.

```bash
make up-gpu
```

**Sem GPU / API externa (alternativa):** embeddings em CPU, LLM na OpenAI ou no Gemini.

```bash
make up
```

Os dois sobem a infra (Qdrant, MLflow, Prefect, MinIO), rodam o bootstrap (indexa o corpus
v1 e registra classificador e prompts no MLflow; não chama o LLM) e então sobem RAG v1/v2,
gateway, MCP e Open WebUI (com GPU, também o `vllm`). No fim, imprimem as URLs (de novo a
qualquer hora com `make urls`).

Por baixo, são quatro chamadas ao Docker Compose. **Com GPU (padrão, RTX 4090):**

```bash
docker compose -f compose.yaml -f compose.gpu.yaml up -d --wait qdrant mlflow prefect minio   # infra
docker compose -f compose.yaml -f compose.gpu.yaml --profile bootstrap run --rm minio-init    # bucket do DVC no MinIO
docker compose -f compose.yaml -f compose.gpu.yaml --profile bootstrap run --rm bootstrap     # indexa o v1, registra no MLflow
docker compose -f compose.yaml -f compose.gpu.yaml up -d --wait                               # vLLM, RAG, gateway, MCP, Open WebUI
```

**Sem GPU / API externa (alternativa):**

```bash
docker compose -f compose.yaml up -d --wait qdrant mlflow prefect minio   # infra
docker compose -f compose.yaml --profile bootstrap run --rm minio-init    # bucket do DVC no MinIO
docker compose -f compose.yaml --profile bootstrap run --rm bootstrap     # indexa o v1, registra no MLflow
docker compose -f compose.yaml up -d --wait                               # RAG, gateway, MCP, Open WebUI
```

O `make up`/`make up-gpu` também exporta `APP_UID`/`APP_GID` (seu usuário) e cria
`runtime/logs`; detalhes na
[etapa 00](docs/etapas/00-visao-geral-setup.md#o-que-o-make-up-gpu-faz-por-baixo).

## Modo 4090 (padrão) x modo notebook (alternativa)

| | Com GPU (padrão, RTX 4090) | Sem GPU / API externa (alternativa) |
|---|---|---|
| Subir a stack | `make up-gpu` | `make up` |
| LLM (`.env`) | `LLM_PROVIDER=vllm`: Qwen2.5-7B-Instruct-AWQ local em `http://localhost:8001/v1`, sem chave | `LLM_PROVIDER=openai` (`gpt-4.1-mini`) ou `gemini` (`gemini-2.5-flash`), com chave |
| Embeddings (BGE-M3) | CUDA | CPU (consultas apenas: o corpus vem com embeddings pré-calculados) |
| Etapa 07 (vLLM) | roda de verdade | **assista o monitor** (o script avisa e sai) |
| Primeiro start | baixa ~5,5 GB de pesos do Qwen2.5-7B-Instruct-AWQ (até 15 min) | mais rápido |

A tabela resume; os comandos para copiar estão nos blocos acima e em cada etapa. Na 4090,
dá ainda para misturar: deixar a v1 na nuvem e pôr só a v2 no modelo local, para o canary
da etapa 08 comparar dois LLMs. Para isso, o `.env` fica com o provider de nuvem e a chave
(`LLM_PROVIDER=openai` + `OPENAI_API_KEY`, como no bloco da alternativa) e a stack sobe com:

```bash
RAG_V2_LLM_PROVIDER=vllm make up-gpu
```

A variável `RAG_V2_LLM_PROVIDER` só existe no `compose.gpu.yaml` e só vale para o
`rag-v2`; sem ela, as duas variantes usam o `LLM_PROVIDER` do `.env`. A imagem do vLLM
(`v0.32.0-cu129`) exige driver NVIDIA ≥ 575.

## Etapas da aula

| Nº | Tema(s) do grupo | Comando principal (na mão) | Min | Guia |
|---|---|---|---|---|
| 00 | Visão geral e setup | `make etapa-00` (infra) | 5 | [00](docs/etapas/00-visao-geral-setup.md) |
| 01 | Data Version Control + validação de dados | `uv run dvc pull` | 8 | [01](docs/etapas/01-dados-dvc-validacao.md) |
| 02 | Feature Store (Feast) | `uv run feast -c feature_repo apply` | 5 | [02](docs/etapas/02-feature-store-feast.md) |
| 03 | Pipelines (Prefect) | `uv run python -m llmops_recap.pipelines.flows index` | 8 | [03](docs/etapas/03-pipelines-prefect.md) |
| 04 | Experiment tracking + avaliação de RAG (MLflow) | `uv run python -m llmops_recap.pipelines.flows evaluate --variant v1` | 8 | [04](docs/etapas/04-tracking-avaliacao-mlflow.md) |
| 05 | Model Registry (MLflow) | `curl` no alias `champion` (API REST do MLflow) | 4 | [05](docs/etapas/05-model-registry.md) |
| 06 | Explainability e Fairness (SHAP) | `uv run python -m llmops_recap.classifier.train --shap-png reports/shap_summary.png` | 5 | [06](docs/etapas/06-explicabilidade-fairness-shap.md) |
| 07 | Serving de modelos pesados (vLLM) | `curl localhost:8001/v1/models` | 5 | [07](docs/etapas/07-serving-vllm.md) |
| 08 | Estratégias de deploy (canary, blue-green, shadow) | `curl -X PUT localhost:8000/admin/config` | 8 | [08](docs/etapas/08-estrategias-deploy-gateway.md) |
| 09 | Monitoramento e data drift (Evidently) | `uv run python -m llmops_recap.monitoring.drift` | 6 | [09](docs/etapas/09-monitoramento-drift-evidently.md) |
| 10 | CI/CD for ML (GitHub Actions + CML) | `uv run python scripts/cml_report.py` + `gh pr create` | 6 | [10](docs/etapas/10-cicd-github-actions-cml.md) |
| 11 | Grand finale: MCP + Open WebUI | `uv run python scripts/etapa_11.py` + Open WebUI | 8 | [11](docs/etapas/11-mcp-open-webui.md) |
| B | Bônus para casa: Kubernetes (kind) | `make k8s-up` | casa | [bônus](docs/etapas/bonus-kubernetes.md) |

A coluna mostra só o comando mais representativo: a sequência completa (2 a 5 comandos)
está no guia de cada etapa, na seção "Comandos (na mão)". Se alguém se perder,
`make etapa-NN` roda a etapa inteira de uma vez.

Total: 76 min + ~4 min de folga. O roteiro de quem conduz está em
[ROTEIRO-MONITOR.md](ROTEIRO-MONITOR.md).

Outros alvos úteis (valem para os dois caminhos, com ou sem GPU):

```bash
make ps      # estado dos containers
make urls    # as URLs da stack
make down    # para a stack e mantém os volumes
make reset   # para e APAGA volumes e o log do gateway
make test
make lint
```

## Troubleshooting

**Porta ocupada.** O `make doctor` lista as portas tomadas por outro processo (8000, 8101,
8102, 5000, 4200, 6333, 9000, 9001, 8765, 3000 e, com GPU, 8001). Descubra quem usa e
feche o programa:

```bash
ss -ltnp
lsof -i :5000
```

Se for uma execução antiga desta stack, pare-a:

```bash
make down
```

**vLLM não responde, chave inválida ou sem cota.** Se o provider falhar, o RAG responde
**HTTP 503** com uma mensagem em português que nomeia o provider e sugere trocar
`LLM_PROVIDER`. Com GPU, confira primeiro se o `vllm` está `healthy` (o primeiro start baixa
~5,5 GB):

```bash
docker compose -f compose.yaml -f compose.gpu.yaml ps vllm
docker compose -f compose.yaml -f compose.gpu.yaml logs vllm
```

Para trocar de provider, edite `LLM_PROVIDER` (e a chave) no `.env` (os blocos `dotenv` do
[setup](#setup-antes-da-aula)) e recrie só os serviços do RAG. Os containers só leem o
`.env` quando são criados, e em CPU eles levam alguns minutos para recarregar o BGE-M3.

**Com GPU (padrão, RTX 4090):**

```bash
docker compose -f compose.yaml -f compose.gpu.yaml up -d rag-v1 rag-v2
```

**Sem GPU / API externa (alternativa):**

```bash
docker compose -f compose.yaml up -d rag-v1 rag-v2
```

Use sempre o mesmo conjunto de `-f` com que a stack subiu: recriar o `rag-v1` só com
`compose.yaml` numa máquina com GPU o põe de volta em CPU e sem o endereço do vLLM do
override. Os comandos das etapas que rodam no host (a avaliação da etapa 04, por exemplo)
leem o `.env` a cada execução, sem reiniciar nada.

**Sem GPU.** Use `make up` e um provider de nuvem (bloco da alternativa no
[setup](#setup-antes-da-aula)). `LLM_PROVIDER=vllm` sem GPU não gera stack trace: o
`make doctor` acusa ❌ e, se a stack subir assim, o RAG responde 503 dizendo que o vLLM não
está acessível. Na etapa 07, assista o monitor.

**`dvc pull` falhou.** O remote `public` (`.dvc/config`) é um Hugging Face Dataset público
lido por HTTP, sem login. Falha quase sempre é rede ou proxy: rode de novo (o `make setup`
só avisa e segue):

```bash
uv run dvc pull -r public
```

Se os dados já estão na máquina, os outros comandos da etapa 01 funcionam mesmo assim. Se o
Hugging Face estiver fora do ar, peça os arquivos de `data/` a um monitor.

**Primeiro start lento.** RAG v1/v2 e MCP carregam o BGE-M3 (~2 GB) **antes** de abrir a
porta, e o healthcheck tem até 4 minutos de tolerância. Com GPU, o primeiro `make up-gpu`
ainda baixa ~5,5 GB do Qwen (até 15 min de tolerância). Em CPU, o `make up` pode ficar
parado em "Waiting" por alguns minutos. É normal.

**`HF_HUB_OFFLINE` / modelo não encontrado.** Os containers que fazem embeddings rodam com
`HF_HUB_OFFLINE=1` e leem o BGE-M3 do cache do host (`HF_CACHE_DIR`, padrão
`~/.cache/huggingface`): eles nunca baixam nada sozinhos. Se o log do `rag-v1` reclamar que
não acha o modelo, rode o setup de novo (o `SKIP_DOCKER=1` pula as imagens) e confira no
doctor o item "BGE-M3 no cache do Hugging Face":

```bash
SKIP_DOCKER=1 make setup
make doctor
```

Se você mudou `HF_CACHE_DIR`, use o mesmo valor no `make setup` e no `make up-gpu` (ou
`make up`).

**Algum serviço não sobe.** `make ps` mostra o estado e os logs mostram o motivo.

**Com GPU (padrão, RTX 4090):**

```bash
make ps
docker compose -f compose.yaml -f compose.gpu.yaml logs rag-v1
```

**Sem GPU / API externa (alternativa):**

```bash
make ps
docker compose -f compose.yaml logs rag-v1
```

Para recomeçar do zero (apaga os volumes e refaz o bootstrap), com GPU:

```bash
make reset && make up-gpu
```

Sem GPU (alternativa):

```bash
make reset && make up
```

## Para mantenedores

**Republicar os dados do DVC.** O remote `public` aponta para o dataset público
`lucas-wa/llmops-recap` no Hugging Face (pasta `dvc-store`), de onde os alunos e o job
`eval` do CI fazem `dvc pull` anônimo. Depois de mudar dados com `dvc add` e commitar os
`.dvc`, envie os objetos novos (o script usa a CLI `hf`):

```bash
HF_TOKEN=... scripts/publish_dvc_store.sh lucas-wa/llmops-recap
```

Para publicar num dataset seu, troque o repo no comando e aponte o remote para ele
(confira sempre com o `dvc pull` num clone limpo):

```bash
uv run dvc remote modify public url https://huggingface.co/datasets/<repo>/resolve/main/dvc-store
uv run dvc pull -r public
```

O remote `minio` (S3 local, bucket `dvc` criado pelo `make up-gpu`/`make up`) existe para
praticar `dvc push` sem tocar no remote público.

**Regenerar o corpus.** O primeiro comando baixa as docs de cada ferramenta num commit fixo
(byte a byte reproduzível; use `GITHUB_TOKEN` para fugir do limite anônimo da API); os
seguintes geram os chunks e os embeddings. Depois: `dvc add` nos artefatos, commit dos
`.dvc` e publicação do store.

```bash
uv run python scripts/build_corpus.py
uv run python -m llmops_recap.ingest.corpus
uv run python -m llmops_recap.index.store export
```

**Regenerar as perguntas rotuladas.** Gera perguntas PT-BR por tópico com o LLM do
`LLM_PROVIDER`; revise à mão antes de versionar `data/golden/topic_train.jsonl` com DVC.
Com GPU (padrão, RTX 4090), no Qwen do vLLM (a stack do `make up-gpu` no ar):

```bash
LLM_PROVIDER=vllm uv run python scripts/gen_topic_data.py --per-topic 40
```

Sem GPU / API externa (alternativa), com a chave do `.env`:

```bash
LLM_PROVIDER=openai uv run python scripts/gen_topic_data.py --per-topic 40
```

**Atualizar o baseline do CI.** Rode a avaliação das duas variantes sem Docker e junte os
resultados em `reports/baseline_metrics.json` (v1 no topo, v2 em `variants.v2`, como está
hoje; o campo `note` registra como foi gerado). O job `eval` do CI não tem GPU: ele avalia
com `openai` (ou `gemini`, conforme o secret), e o baseline atual é do `gpt-4.1-mini`. Por
isso o baseline se gera com o provider de nuvem, mesmo numa máquina com GPU (a variável na
frente do comando vence o `.env`; a chave continua vindo do `.env`):

```bash
LLM_PROVIDER=openai uv run python -m llmops_recap.evaluation.evaluate --variant v1 --qdrant memory --mlflow-uri sqlite:///runtime/mlflow.db
LLM_PROVIDER=openai uv run python -m llmops_recap.evaluation.evaluate --variant v2 --qdrant memory --mlflow-uri sqlite:///runtime/mlflow.db
```

**Versões pinadas.** Dependências Python no `uv.lock` (commitado); imagens Docker com tag
exata em `compose.yaml` e `compose.gpu.yaml` (nunca `latest`); actions com versão exata em
`.github/workflows/ci.yml`; kind e ingress-nginx no `Makefile`. Dois pontos delicados:

- **pandas 3 x Feast:** todo release do Feast declara `pandas<3`; o `pyproject.toml` força
  `pandas>=3.1.2` com `override-dependencies` do uv (os testes em `tests/features` cobrem os
  caminhos usados).
- **pandas 3 x Evidently:** o Evidently importa um helper privado removido no pandas 3;
  `src/llmops_recap/monitoring/drift.py` recoloca um equivalente mínimo antes do import.

Ao subir qualquer uma dessas versões, rode `make test` e um ensaio completo das etapas.

**Checar a documentação.** O checker confere que todo caminho citado nos `.md` existe (as
regras estão no docstring do script); o teste `tests/test_docs_links.py` roda o mesmo
checker no CI.

```bash
uv run python scripts/check_docs_links.py
```

## Créditos e licenças

O corpus é um snapshot da documentação oficial de cada ferramenta (Apache-2.0, MIT ou
CC-BY-4.0), redistribuído sem modificações. Repositórios, commits e licenças de cada
arquivo estão em [data/corpus/raw/SOURCES.md](data/corpus/raw/SOURCES.md).
