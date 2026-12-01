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
`LLM_PROVIDER=openai`, `gemini` ou `vllm` (o vLLM só em máquina com GPU). Os três falam a
mesma API (a da OpenAI), então o código não muda quando o provider muda. É o primeiro
princípio de LLMOps que você vai ver hoje: **desacoplar o sistema do fornecedor do modelo**.

## Comando

```bash
make etapa-00
```

Roda o `make doctor`, mostra o estado dos containers e imprime as URLs da stack.
Pré-requisito: `make up` (ou `make up-gpu`) já rodou. Se ainda não, veja o
[setup no README](../../README.md#setup-antes-da-aula).

## O que observar

- O `doctor` termina com **"Tudo pronto para a aula"**. ❌ é crítico, ⚠️ é só aviso (sem
  GPU, por exemplo, é aviso: você assiste a etapa 07).
- A tabela de serviços: `qdrant`, `mlflow`, `prefect`, `minio`, `rag-v1`, `rag-v2`,
  `gateway`, `mcp` e `open-webui` com status `healthy` (com GPU, também `vllm`).
- As URLs que vamos usar a aula toda:
  - Gateway: http://localhost:8000/docs
  - MLflow: http://localhost:5000
  - Prefect: http://localhost:4200
  - Qdrant: http://localhost:6333/dashboard
  - Open WebUI: http://localhost:3000
- Abra o Qdrant dashboard: a coleção `mlops_docs` já existe com 251 pontos (o corpus v1),
  indexada pelo bootstrap do `make up`.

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
- Rode `make ps` e `docker compose logs gateway` para ver os logs de um serviço.
