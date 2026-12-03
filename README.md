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
- [uv](https://docs.astral.sh/uv/) (instala sem sudo: `curl -LsSf https://astral.sh/uv/install.sh | sh`).
  O uv baixa o Python 3.11 sozinho.
- Uma chave de API da **OpenAI** ou do **Gemini** (o nível gratuito do Gemini serve).
- ~30 GB livres em disco (imagens Docker, BGE-M3, volumes; com GPU, mais ~11 GB do vLLM).
- Opcional: GPU NVIDIA (a aula foi pensada para RTX 4090) com driver **≥ 575** e o
  NVIDIA Container Toolkit, para servir o LLM localmente com vLLM.

## Setup antes da aula

Faça isto **dias antes**, com internet boa. Tudo é idempotente: pode rodar de novo.

```bash
git clone <url-do-seu-fork> && cd ceia-ufg-llmops-practice
cp .env.example .env        # preencha LLM_PROVIDER e a chave (OPENAI_API_KEY ou GEMINI_API_KEY)
make setup                  # uv sync, dvc pull, imagens Docker e o modelo BGE-M3 (~2,3 GB)
make doctor                 # tem que terminar com "Tudo pronto para a aula"
```

O `make setup` (`scripts/setup.sh`) cria o `.env` se ele não existir, instala o ambiente
Python, baixa os dados versionados com DVC do remote público, baixa/constrói as imagens e
coloca o BGE-M3 no cache do Hugging Face que os containers montam.

O `make doctor` (`scripts/doctor.py`) confere Docker sem sudo, portas livres, `.env`, se a
chave funciona (sem nunca imprimi-la), GPU, dados do DVC, BGE-M3 no cache e espaço em
disco. ❌ é crítico (corrija antes da aula); ⚠️ é só aviso.

No dia, **15 minutos antes**, suba a stack:

```bash
make up        # notebook / sem GPU
make up-gpu    # máquina com GPU NVIDIA (vLLM + embeddings em CUDA)
```

O `make up` sobe a infra (Qdrant, MLflow, Prefect, MinIO), roda o bootstrap (indexa o
corpus v1 e registra classificador e prompts no MLflow) e então sobe RAG v1/v2, gateway,
MCP e Open WebUI. No fim, imprime as URLs (de novo a qualquer hora com `make urls`).

Por baixo, são quatro chamadas ao Docker Compose (com GPU, acrescente
`-f compose.yaml -f compose.gpu.yaml` a cada uma):

```bash
docker compose up -d --wait qdrant mlflow prefect minio   # infra
docker compose --profile bootstrap run --rm minio-init    # bucket do DVC no MinIO
docker compose --profile bootstrap run --rm bootstrap     # indexa o v1, registra no MLflow
docker compose up -d --wait                               # RAG, gateway, MCP, Open WebUI
```

O `make up` também exporta `APP_UID`/`APP_GID` (seu usuário) e cria `runtime/logs`; detalhes
na [etapa 00](docs/etapas/00-visao-geral-setup.md#o-que-o-make-up-faz-por-baixo).

## Modo 4090 x modo notebook

| | Máquina com GPU (RTX 4090) | Notebook sem GPU |
|---|---|---|
| Subir a stack | `make up-gpu` | `make up` |
| LLM | `LLM_PROVIDER=openai` ou `gemini`; vLLM local disponível em `http://localhost:8001/v1` | `LLM_PROVIDER=openai` ou `gemini` |
| Embeddings (BGE-M3) | CUDA | CPU (consultas apenas: o corpus vem com embeddings pré-calculados) |
| Etapa 07 (vLLM) | roda de verdade | **assista o monitor** (o script avisa e sai) |
| Primeiro start | baixa ~5,5 GB de pesos do Qwen2.5-7B-Instruct-AWQ (até 15 min) | mais rápido |

Na 4090, dá para colocar só a v2 no modelo local e deixar a v1 na nuvem:
`RAG_V2_LLM_PROVIDER=vllm make up-gpu`. Para usar o vLLM em tudo, `LLM_PROVIDER=vllm` no
`.env`. A imagem do vLLM (`v0.32.0-cu129`) exige driver NVIDIA ≥ 575.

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

Outros alvos úteis: `make ps` (estado dos containers), `make urls`, `make down` (para a
stack e mantém os volumes), `make reset` (para e **apaga** volumes e o log do gateway),
`make test` e `make lint`.

## Troubleshooting

**Porta ocupada.** O `make doctor` lista as portas tomadas por outro processo (8000, 8101,
8102, 5000, 4200, 6333, 9000, 9001, 8765, 3000 e, com GPU, 8001). Descubra quem usa com
`ss -ltnp` ou `lsof -i :5000` e feche o programa. Se for uma execução antiga desta stack,
`make down` resolve.

**Chave inválida ou sem cota.** O `make doctor` testa a chave com uma chamada leve. Na aula,
se o provider falhar, o RAG responde **HTTP 503** com uma mensagem em português que nomeia o
provider e sugere trocar `LLM_PROVIDER`. Para trocar: edite `LLM_PROVIDER` (e a chave) no
`.env` e recrie só os serviços do RAG com `docker compose up -d rag-v1 rag-v2` (com GPU:
`docker compose -f compose.yaml -f compose.gpu.yaml up -d rag-v1 rag-v2`). Os containers só
leem o `.env` quando são criados, e em CPU eles levam alguns minutos para recarregar o
BGE-M3. Os comandos das etapas que rodam no host (a avaliação da etapa 04, por exemplo)
leem o `.env` a cada execução, sem reiniciar nada.

**Sem GPU.** Use `make up` e um provider de nuvem. `LLM_PROVIDER=vllm` sem GPU não gera
stack trace: o RAG responde 503 dizendo que o vLLM não está acessível. Na etapa 07, assista
o monitor.

**`dvc pull` falhou.** O remote `public` (`.dvc/config`) é um Hugging Face Dataset público
lido por HTTP, sem login. Falha quase sempre é rede ou proxy: rode de novo
`uv run dvc pull -r public` (o `make setup` só avisa e segue). Se os dados já estão na
máquina, os outros comandos da etapa 01 funcionam mesmo assim. Se o Hugging Face estiver
fora do ar, peça os arquivos de `data/` a um monitor.

**Primeiro start lento.** RAG v1/v2 e MCP carregam o BGE-M3 (~2 GB) **antes** de abrir a
porta, e o healthcheck tem até 4 minutos de tolerância: em CPU, o `make up` pode ficar
parado em "Waiting" por alguns minutos. É normal. Com GPU, o primeiro `make up-gpu` ainda
baixa ~5,5 GB do Qwen (até 15 min de tolerância).

**`HF_HUB_OFFLINE` / modelo não encontrado.** Os containers que fazem embeddings rodam com
`HF_HUB_OFFLINE=1` e leem o BGE-M3 do cache do host (`HF_CACHE_DIR`, padrão
`~/.cache/huggingface`): eles nunca baixam nada sozinhos. Se o log do `rag-v1` reclamar que
não acha o modelo, rode `make setup` de novo (`SKIP_DOCKER=1 make setup` pula as imagens) e confira com
`make doctor` o item "BGE-M3 no cache do Hugging Face". Se você mudou `HF_CACHE_DIR`, use o
mesmo valor no `make setup` e no `make up`.

**Algum serviço não sobe.** `make ps` mostra o estado; `docker compose logs <serviço>`
(ex.: `docker compose logs rag-v1`) mostra o motivo. Para recomeçar do zero:
`make reset && make up`.

## Para mantenedores

**Republicar os dados do DVC.** O remote `public` aponta para o dataset público
`lucas-wa/llmops-recap` no Hugging Face (pasta `dvc-store`), de onde os alunos e o job
`eval` do CI fazem `dvc pull` anônimo. Depois de mudar dados com `dvc add` e commitar os
`.dvc`, envie os objetos novos (o script usa a CLI `hf`):

```bash
HF_TOKEN=... scripts/publish_dvc_store.sh lucas-wa/llmops-recap
```

Para publicar num dataset seu, troque o repo no comando e aponte o remote para ele:
`uv run dvc remote modify public url https://huggingface.co/datasets/<repo>/resolve/main/dvc-store`.
Confira sempre com `uv run dvc pull -r public` num clone limpo. O remote `minio` (S3 local, bucket `dvc` criado pelo `make up`) existe para
praticar `dvc push` sem tocar no remote público.

**Regenerar o corpus.** `uv run python scripts/build_corpus.py` baixa as docs de cada
ferramenta num commit fixo (byte a byte reproduzível; use `GITHUB_TOKEN` para fugir do
limite anônimo da API). Depois: chunks (`python -m llmops_recap.ingest.corpus`), embeddings
(`python -m llmops_recap.index.store export`), `dvc add` nos artefatos, commit dos `.dvc` e
publicação do store.

**Regenerar as perguntas rotuladas.** `uv run python scripts/gen_topic_data.py --per-topic 40`
gera perguntas PT-BR por tópico com o LLM do `.env`; revise à mão antes de versionar
`data/golden/topic_train.jsonl` com DVC.

**Atualizar o baseline do CI.** Rode a avaliação das duas variantes sem Docker e junte os
resultados em `reports/baseline_metrics.json` (v1 no topo, v2 em `variants.v2`, como está
hoje; o campo `note` registra como foi gerado):

```bash
uv run python -m llmops_recap.evaluation.evaluate --variant v1 --qdrant memory --mlflow-uri sqlite:///runtime/mlflow.db
uv run python -m llmops_recap.evaluation.evaluate --variant v2 --qdrant memory --mlflow-uri sqlite:///runtime/mlflow.db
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

**Checar a documentação.** `uv run python scripts/check_docs_links.py` confere que todo
caminho citado nos `.md` existe (as regras estão no docstring do script); o teste
`tests/test_docs_links.py` roda o mesmo checker no CI.

## Créditos e licenças

O corpus é um snapshot da documentação oficial de cada ferramenta (Apache-2.0, MIT ou
CC-BY-4.0), redistribuído sem modificações. Repositórios, commits e licenças de cada
arquivo estão em [data/corpus/raw/SOURCES.md](data/corpus/raw/SOURCES.md).
