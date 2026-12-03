# Etapa 00 — Visão geral e setup

[Índice](../../README.md#etapas-da-aula) · [Próxima →](01-dados-dvc-validacao.md)

## Tema(s) do grupo

Abertura: o sistema que vamos operar e como ele junta os 13 temas do grupo.

## Conceito em 3 parágrafos

MLOps é a disciplina de levar modelos para produção e mantê-los lá: versionar dados,
rastrear experimentos, automatizar pipelines, implantar com segurança e monitorar. **LLMOps**
é o mesmo raciocínio aplicado a sistemas com LLM, em que o "modelo" é uma composição: um
LLM (muitas vezes de terceiros), um prompt, um índice de documentos e componentes auxiliares
treinados por nós.

O sistema desta aula é um **assistente RAG** (Retrieval-Augmented Generation) sobre a
documentação das próprias ferramentas que estudamos. A pergunta vira um embedding, o Qdrant
devolve os trechos de documentação mais parecidos, e o LLM responde usando só esses
trechos. Em volta disso estão todas as peças de MLOps: DVC nos dados, Great Expectations na
validação, Feast nas features, Prefect nos pipelines, MLflow no tracking e no registry,
SHAP no classificador auxiliar, vLLM no serving, um gateway com estratégias de deploy,
Evidently no monitoramento, GitHub Actions + CML no CI e, por fim, um servidor MCP.

Tudo roda localmente com Docker Compose e o LLM é trocável por uma variável:
`LLM_PROVIDER=vllm` (o padrão da aula: o Qwen2.5-7B-Instruct-AWQ na RTX 4090), `openai` ou
`gemini` (a alternativa sem GPU, com chave). Os três falam a mesma API (a da OpenAI), então
o código não muda quando o provider muda. É o primeiro princípio de LLMOps que você vai ver
hoje: **desacoplar o sistema do fornecedor do modelo**.

## Comando

```bash
make etapa-00
```

Roda o `make doctor`, mostra o estado dos containers e imprime as URLs da stack.
Pré-requisito: a stack já subiu. Se ainda não, veja o
[setup no README](../../README.md#setup-antes-da-aula) e suba.

**Com GPU (padrão, RTX 4090):** o `.env` com `LLM_PROVIDER=vllm` (o padrão do
`.env.example`) e a stack com vLLM e embeddings em CUDA.

```dotenv
LLM_PROVIDER=vllm
```

```bash
make up-gpu
```

**Sem GPU / API externa (alternativa):** o `.env` com um provider de nuvem e a chave, e a
stack em CPU.

```dotenv
LLM_PROVIDER=openai
OPENAI_API_KEY=sua-chave-openai
```

```bash
make up
```

Com Gemini, o `.env` fica assim (a stack sobe com o mesmo `make up`):

```dotenv
LLM_PROVIDER=gemini
GEMINI_API_KEY=sua-chave-gemini
```

A infraestrutura (`setup`, `doctor`, `up`, `down`, `reset`, `ps`, `urls`) continua no
`make`. A partir da etapa 01, cada página traz os **comandos na mão**: as ferramentas de
verdade de cada tema (`dvc`, `feast`, `curl` na API do MLflow, do vLLM e do gateway...), e
o `make etapa-NN` fica como atalho.

### O que o `make up-gpu` faz por baixo

São quatro chamadas ao `docker compose`, nesta ordem. O bootstrap não chama o LLM: só
indexa e treina.

**Com GPU (padrão, RTX 4090)**, o `make up-gpu` (o `compose.gpu.yaml` acrescenta o serviço
`vllm` e põe os embeddings do RAG em CUDA):

```bash
export APP_UID=$(id -u) APP_GID=$(id -g)   # containers com o seu usuário (bind mounts graváveis)
mkdir -p runtime/logs
docker compose -f compose.yaml -f compose.gpu.yaml up -d --wait qdrant mlflow prefect minio  # 1. infra
docker compose -f compose.yaml -f compose.gpu.yaml --profile bootstrap run --rm minio-init   # 2. bucket `dvc` no MinIO
docker compose -f compose.yaml -f compose.gpu.yaml --profile bootstrap run --rm bootstrap    # 3. indexa o v1, registra no MLflow
docker compose -f compose.yaml -f compose.gpu.yaml up -d --wait                              # 4. vLLM, RAG, gateway, MCP, Open WebUI
```

Os dois `-f` são mesclados em uma configuração só, na ordem: o `compose.gpu.yaml` é um
*override* aplicado por cima do `compose.yaml`. Serviços com o mesmo nome (`rag-v1`,
`rag-v2`, `gateway`...) recebem os campos do override, serviços novos (`vllm`) são
acrescentados e o resto (como o `minio-init`) vem do `compose.yaml` sem mudança; o resultado
aparece em `docker compose -f compose.yaml -f compose.gpu.yaml config` (não cole essa saída
em lugar nenhum: ela traz as chaves do `.env`). Já o `--profile bootstrap` liga os serviços
marcados com `profiles: ["bootstrap"]`, que ficam de fora de um `up` comum e rodam uma vez,
por nome, com `run --rm`.

**Sem GPU / API externa (alternativa)**, o `make up`:

```bash
export APP_UID=$(id -u) APP_GID=$(id -g)
mkdir -p runtime/logs
docker compose -f compose.yaml up -d --wait qdrant mlflow prefect minio    # 1. infra
docker compose -f compose.yaml --profile bootstrap run --rm minio-init     # 2. bucket `dvc` no MinIO
docker compose -f compose.yaml --profile bootstrap run --rm bootstrap      # 3. indexa o v1, registra no MLflow
docker compose -f compose.yaml up -d --wait                                # 4. RAG v1/v2, gateway, MCP, Open WebUI
```

Para ver o estado e os logs de um serviço, use o mesmo conjunto de `-f`. Com GPU (padrão):

```bash
docker compose -f compose.yaml -f compose.gpu.yaml ps
docker compose -f compose.yaml -f compose.gpu.yaml logs gateway
```

Sem GPU (alternativa):

```bash
docker compose -f compose.yaml ps
docker compose -f compose.yaml logs gateway
```

## O que observar

- O `doctor` termina com **"Tudo pronto para a aula"**. ❌ é crítico, ⚠️ é só aviso. Com
  GPU, o item `LLM provider 'vllm'` mostra "vLLM respondendo em http://localhost:8001/v1".
  Sem GPU, a linha da GPU avisa que você assiste a etapa 07, e o item do provider confere a
  chave da OpenAI ou do Gemini (`LLM_PROVIDER=vllm` sem GPU é ❌).
- A tabela de serviços: `qdrant`, `mlflow`, `prefect`, `minio`, `rag-v1`, `rag-v2`,
  `gateway`, `mcp` e `open-webui` com status `healthy` (com GPU, também `vllm`).
- As URLs que vamos usar a aula toda:
  - Gateway: http://localhost:8000/docs
  - MLflow: http://localhost:5000
  - Prefect: http://localhost:4200
  - Qdrant: http://localhost:6333/dashboard
  - Open WebUI: http://localhost:3000
- Abra o Qdrant dashboard: a coleção `mlops_docs` já existe com 251 pontos (o corpus v1),
  indexada pelo bootstrap do `make up-gpu` (ou do `make up`).

## Onde está no código

- `Makefile`: todos os alvos (`setup`, `doctor`, `up`, `up-gpu`, `etapa-NN`).
- `scripts/doctor.py`: as checagens do ambiente.
- `compose.yaml` e `compose.gpu.yaml`: os serviços e as portas.
- `.env.example`: todas as configurações (provider, chaves, URLs).
- `src/llmops_recap/config.py` e `src/llmops_recap/llm.py`: settings e o client único.
- Visão completa: [arquitetura](../arquitetura.md).

## Pergunta para pensar

Num RAG, o que é "o modelo" que precisa ser versionado: o LLM, o prompt, o índice de
documentos, o classificador auxiliar? O que acontece com a qualidade das respostas se só um
deles mudar?

## Para ir além

- Leia o `compose.yaml` e repare na ordem de subida (`depends_on` com
  `condition: service_healthy`) e no job `bootstrap`, que roda uma vez antes do RAG.
- Rode `make ps` e os comandos de logs acima (com o `-f` do seu caminho) para ver os logs
  de um serviço.
