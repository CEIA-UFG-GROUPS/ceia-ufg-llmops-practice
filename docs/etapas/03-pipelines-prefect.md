# Etapa 03 — Pipelines de indexação e treino (Prefect)

[← Anterior](02-feature-store-feast.md) · [Índice](../../README.md#etapas-da-aula) · [Próxima →](04-tracking-avaliacao-mlflow.md)

## Tema(s) do grupo

Pipelines / orquestração (Prefect).

## Conceito em 3 parágrafos

Até agora rodamos passos soltos. Em produção, eles viram um **pipeline**: uma sequência de
tarefas com dependências, que pode ser reexecutada, agendada e observada. Um orquestrador
cuida do que é chato e importante: registrar cada execução, guardar logs, mostrar onde
falhou, refazer tentativas, disparar por agenda ou por evento.

No **Prefect**, um pipeline é uma função Python decorada com `@flow`, e cada passo é uma
`@task`. Não há DSL nem YAML: o código é o pipeline. Cada execução vira um *flow run*
na UI, com o grafo das tasks, a duração e os logs de cada uma. Aqui os nomes das tasks
estão em português para a UI contar a história da aula.

Temos dois flows principais. **`indexacao-corpus`**: carrega e fatia o corpus → valida
com Great Expectations (se falhar, o flow termina FAILED e nada é indexado) → calcula e
materializa as features no Feast → obtém os embeddings (pré-calculados para o v1) →
indexa no Qdrant. **`treino-classificador`**: separa treino e teste (80/20 estratificado)
→ treina o classificador de tópico → avalia (acurácia e fairness) → gera o resumo SHAP →
registra prompts e modelo no MLflow. O bootstrap do `make up-gpu` (ou do `make up`) já rodou os dois uma vez; agora
você roda de novo e vê tudo na UI.

## Comandos (na mão)

Pré-requisito: a stack no ar, com Prefect, MLflow e Qdrant: `make up-gpu` (padrão, RTX
4090) ou `make up` (alternativa sem GPU), como na [etapa 00](00-visao-geral-setup.md#comando).
Nenhum dos dois flows chama o LLM, então os comandos abaixo são os mesmos nos dois caminhos;
o BGE-M3 do host usa a GPU sozinho quando ela existe (`EMBEDDING_DEVICE=auto`).

1. Aponte o cliente do Prefect para o servidor da stack (vale para este terminal e para a
   etapa 04):

   ```bash
   export PREFECT_API_URL=http://localhost:4200/api
   ```

   Sem isso, o Prefect sobe um servidor temporário só para a execução e os runs não aparecem
   na UI.

2. Rode o flow de indexação do corpus v1:

   ```bash
   uv run python -m llmops_recap.pipelines.flows index --version v1
   ```

   Observe: os logs de cada task em português e, no fim, "251 pontos indexados (corpus v1)."

3. Rode o flow de treino do classificador:

   ```bash
   uv run python -m llmops_recap.pipelines.flows train
   ```

   Observe: a última linha, "Classificador registrado: topic-classifier versão N." (é o N que
   a etapa 05 mostra no registry).

**Atalho / plano B:** já exporta o `PREFECT_API_URL` e roda os dois flows.

```bash
make etapa-03
```

## O que observar

- No terminal, os logs de cada task em português ("Indexação concluída: 251 pontos.").
- **Prefect** (http://localhost:4200 → Runs): o flow run `indexacao-v1` e um run de
  `treino-classificador`, com as tasks `carregar e fatiar o corpus`,
  `validar chunks (Great Expectations)`, `calcular features e materializar (Feast)`,
  `obter embeddings (BGE-M3)`, `indexar no Qdrant` e, no treino,
  `treinar classificador (TF-IDF + LogReg)`, `explicar com SHAP`,
  `registrar modelo (MLflow Model Registry)`. Os runs do bootstrap também estão lá.
- **MLflow** (http://localhost:5000): experimento `topic-classifier` com um run novo
  (params, métricas `accuracy` e `fairness_gap`, o PNG do SHAP como artefato).
- **Qdrant** dashboard: a coleção `mlops_docs` foi recriada com 251 pontos.

## Onde está no código

- `src/llmops_recap/pipelines/flows.py`: os flows e tasks (`indexing_flow`,
  `training_flow`, `evaluation_flow`) e o CLI.
- `src/llmops_recap/index/store.py`: criação da coleção e upsert no Qdrant.
- `src/llmops_recap/index/embeddings.py`: o embedder BGE-M3 (GPU se houver, senão CPU).
- `src/llmops_recap/classifier/train.py`: o classificador.
- `tests/pipelines/test_flows.py`: os flows rodando com `prefect_test_harness`, Qdrant em
  memória e MLflow num diretório temporário.

## Pergunta para pensar

O flow de indexação **apaga e recria** a coleção do Qdrant. O que acontece com as perguntas
que chegam ao RAG durante esses segundos? Como você faria a troca sem janela de
indisponibilidade (dica: duas coleções e um alias que aponta para a ativa)?

## Para ir além

- Indexe o corpus v2 (recalcula os embeddings com BGE-M3: segundos na 4090, minutos em
  CPU):

  ```bash
  uv run python -m llmops_recap.pipelines.flows index --version v2
  ```

- Sem Docker, os flows rodam com Qdrant em memória e MLflow em SQLite (o Prefect sobe um
  servidor temporário):

  ```bash
  uv run python -m llmops_recap.pipelines.flows index --qdrant memory
  uv run python -m llmops_recap.pipelines.flows train --mlflow-uri sqlite:///runtime/mlflow.db
  ```
- Na UI do Prefect, explore *Deployments* e *Automations*: é ali que um flow vira agendado.
