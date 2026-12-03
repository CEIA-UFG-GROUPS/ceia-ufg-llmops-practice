# Prática final LLMOps — Recapitulação do grupo DevOps/MLOps (UFG)

**Data:** 2026-11-30 · **Status:** aprovado (sessão de grilling)

## Objetivo

Um repositório que todos os alunos executam numa aula final de **1h20**, sem slides, em formato
Rocketseat (teoria explicada junto da prática). Ele recapitula os 13 temas do grupo com foco em
**LLMOps**, construindo/operando **um único sistema**: um assistente RAG sobre a documentação das
ferramentas MLOps, exposto por um servidor MCP e usado via Open WebUI.

## Formato da aula

- **Tour guiado, tudo pronto**: ninguém escreve código na aula. Em cada etapa o monitor
  roda **na mão** 2–5 comandos das próprias ferramentas (`dvc`, `feast`, flows do Prefect,
  `curl` no MLflow/vLLM/gateway...), listados na doc da etapa, e explica o que aparece; a
  infra (`setup`, `doctor`, `up`, `down`...) fica no `make`, e `make etapa-NN` continua como
  atalho / plano B. O repo também serve como material de estudo depois.
- **1 monitor conduz** (live), **monitores de apoio** tiram dúvidas.
- **Nível misto**: cada etapa tem doc curta autoexplicativa.
- **Setup antes da aula**: `make setup` + `make doctor` dias antes; a aula começa com tudo verde.

## Ambiente

- Máquinas: Linux nativo, Docker instalado, internet liberada, **sem sudo** (usuário no grupo docker).
- RTX 4090 (24 GB) por aluno: é o caminho **padrão** (`make up-gpu`, `LLM_PROVIDER=vllm` no `.env.example`). Também deve funcionar em **notebook sem GPU** (modo API, alternativa: `make up` + `LLM_PROVIDER=openai|gemini`).
- Python 3.11 + **uv**. Docs em **PT-BR**; código, identificadores, comentários e commits em **inglês**.

## Decisões de stack

| Tema | Escolha |
|---|---|
| LLM | `LLM_PROVIDER=openai\|gemini\|vllm`, client único OpenAI SDK (Gemini via endpoint compatível OpenAI). Local: **vLLM** servindo **Qwen2.5-7B-Instruct-AWQ** |
| Embeddings / vetores | **BGE-M3** (sentence-transformers) local, GPU se houver, senão CPU; **Qdrant**; embeddings do corpus pré-computados e baixados no setup |
| Corpus | Snapshot de docs (Apache-2.0) de MLflow, DVC, Prefect, Evidently, Feast, vLLM, Great Expectations, Kubernetes, MCP etc. v1 → v2 versionado |
| Data Version Control | **DVC**; remote padrão **público só-leitura (Hugging Face Dataset via HTTP)**; remote `minio` local para praticar `dvc push` |
| Validação / testes | **Great Expectations** sobre os chunks + **Pytest** |
| Feature Store | **Feast** (features por chunk: tamanho, frescor, qualidade da fonte) usadas no reranking |
| Modelo auxiliar | **Classificador de tópico** sklearn (TF-IDF + LogReg) que prevê um dos 13 temas da pergunta e filtra o retrieval |
| Pipelines | **Prefect** (indexação, treino, avaliação) |
| Experiment tracking | **MLflow** (self-hosted) |
| Model Registry | **MLflow Registry**: classificador com alias `champion` + prompts versionados no Prompt Registry |
| Avaliação RAG | **Script próprio**: hit@k + LLM-as-judge (fidelidade e relevância, 1–5), golden set ~30 perguntas |
| Explainability / Fairness | **SHAP** no classificador; fairness = gap de acurácia entre o melhor e o pior tema (dados de treino do classificador só em PT-BR, ~40 perguntas por tema geradas via LLM + revisão) |
| Serving pesado | vLLM na 4090 (perfil GPU) |
| Estratégias de deploy | **Gateway FastAPI próprio**: canary (% configurável), blue-green, shadow entre RAG v1 e v2 (diferem por prompt) |
| Monitoramento / drift | **Gerador de tráfego** + **Evidently** sobre o log do gateway |
| CI/CD | **Fork + PR**: GitHub Actions roda testes + avaliação; **CML** comenta métricas no PR |
| MCP | **FastMCP** (streamable HTTP). Tools: `ask`, `search_docs`, consultas MLflow, controle do gateway |
| Cliente | **Open WebUI** (chat com o RAG via gateway OpenAI-compatível + tools MCP) |
| Kubernetes | **Bônus para casa** (kind): RAG v1/v2 + canary |
| Infra | `compose.yaml` (núcleo, sem GPU) + `compose.gpu.yaml` (vLLM, embeddings em CUDA) |

## Roteiro (80 min)

| # | Etapa | Temas | Min |
|---|---|---|---|
| 00 | Setup / visão geral | — | 5 |
| 01 | Dados: DVC + Great Expectations/Pytest | DVC, Validação | 8 |
| 02 | Feature Store | Feast | 5 |
| 03 | Pipelines de indexação e treino | Prefect | 8 |
| 04 | Experiment tracking + avaliação | MLflow | 8 |
| 05 | Model Registry | MLflow Registry | 4 |
| 06 | Explainability e Fairness | SHAP | 5 |
| 07 | Servindo modelos pesados | vLLM | 5 |
| 08 | Estratégias de deploy | Gateway | 8 |
| 09 | Monitoramento e drift | Evidently | 6 |
| 10 | CI/CD for ML | GitHub Actions + CML | 6 |
| 11 | Grand finale: MCP + Open WebUI | MCP | 8 |
| B | Bônus Kubernetes | kind | casa |

Folga ≈ 4 min.

## Suposições confirmadas

1. Remote DVC público num Hugging Face Dataset criado pelo grupo (o repo traz placeholder configurável).
2. v1 vs v2 do gateway diferem por **prompt** (mesmo provider) → canary funciona para todos; quem tem GPU pode apontar v2 para vLLM.
3. Gemini via endpoint compatível OpenAI.
4. Corpus ~200–400 chunks; v2 adiciona docs novas.
5. Sem GPU: etapa 07 é "assistir o monitor"; BGE-M3 em CPU só para queries.
