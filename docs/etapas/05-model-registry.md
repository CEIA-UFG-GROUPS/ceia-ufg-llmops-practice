# Etapa 05 — Model Registry e Prompt Registry (MLflow)

[← Anterior](04-tracking-avaliacao-mlflow.md) · [Índice](../../README.md#etapas-da-aula) · [Próxima →](06-explicabilidade-fairness-shap.md)

## Tema(s) do grupo

Model Registry (MLflow).

## Conceito em 3 parágrafos

O tracking guarda **todas** as execuções; o **Model Registry** guarda os modelos que
importam, com nome, versões numeradas e **aliases**. Um alias (`champion`, `challenger`) é
um ponteiro móvel: a aplicação carrega `models:/topic-classifier@champion` e não precisa
saber se isso é a versão 1 ou a 7. Promover um modelo é mover o alias; rollback é movê-lo
de volta. O código de serving não muda.

Nosso flow de treino registra uma versão nova do `topic-classifier` a cada execução, mas
só move o `champion` quando a nova versão tem **acurácia maior ou igual** à da champion
atual. É uma política de promoção simples, escrita em código e auditável. Na etapa 03 você
treinou de novo com os mesmos dados e a mesma semente: a acurácia empatou e o alias andou.

Em LLMOps, o **prompt** também é um artefato versionado. O MLflow tem um **Prompt
Registry**: o prompt `rag-system` tem versões, e os aliases `rag-v1` e `rag-v2` apontam
para a versão que cada variante do RAG usa. Mudar o comportamento do assistente vira
registrar um prompt novo e mover um alias, com histórico, em vez de editar uma string
perdida no código. Se o MLflow estiver fora, o RAG usa o fallback local de
`src/llmops_recap/rag/prompts.py` e continua respondendo.

## Comandos (na mão)

Pré-requisito: MLflow no ar (`make up-gpu`, padrão; ou `make up`, alternativa) e a etapa
03 feita. Nada aqui chama o LLM: os comandos são os mesmos nos dois caminhos.

1. Pergunte ao registry, pela API REST do MLflow, qual versão está por trás do alias
   `champion` (é o que o RAG resolve ao carregar `models:/topic-classifier@champion`):

   ```bash
   curl -s "http://localhost:5000/api/2.0/mlflow/registered-models/alias?name=topic-classifier&alias=champion"
   ```

   Observe: `"version"`, o `run_id` do treino que gerou o modelo e `"aliases": ["champion"]`.

2. Liste o modelo registrado com todos os aliases:

   ```bash
   curl -s "http://localhost:5000/api/2.0/mlflow/registered-models/get?name=topic-classifier"
   ```

3. O prompt também é um artefato do registry: resolva o alias `rag-v2` do prompt
   `rag-system`:

   ```bash
   curl -s "http://localhost:5000/api/2.0/mlflow/registered-models/alias?name=rag-system&alias=rag-v2"
   ```

   Observe: a versão do prompt e as tags (`variant`, `mlflow.prompt.text` com o template).

4. A visão de tudo junto (tabela de versões com `accuracy` e `fairness_gap`, e o texto dos
   dois prompts):

   ```bash
   uv run python scripts/etapa_05.py
   ```

**Atalho / plano B:** roda o passo 4.

```bash
make etapa-05
```

## O que observar

- Passo 4, **seção 1**: a tabela de versões do `topic-classifier` com `accuracy` (~0,857),
  `fairness_gap` (0,400) e qual versão tem o alias `champion` (a do bootstrap e a da etapa
  03; o alias está na mais recente).
- A linha "O RAG carrega models:/topic-classifier@champion -> versão N".
- Passo 4, **seção 2**: as versões do prompt `rag-system`, os aliases `rag-v1`/`rag-v2` e o texto de
  cada template (repare nas regras de citação e de recusa do v2).
- **MLflow** (http://localhost:5000): aba **Models** → `topic-classifier` (versões e
  aliases) e aba **Prompts** → `rag-system`.

## Onde está no código

- `src/llmops_recap/tracking/registry.py`: registro do classificador, a regra do
  `champion`, registro e leitura dos prompts com fallback.
- `src/llmops_recap/rag/service.py`: o RAG carrega a champion e o prompt **na
  inicialização**.
- `tests/tracking/test_registry.py`: a política de promoção testada com MLflow em SQLite.
- `scripts/etapa_05.py`: o roteiro desta etapa.

## Pergunta para pensar

O RAG carrega a champion só quando o container sobe. Se você mover o alias agora, quando a
mudança chega em produção? Isso é bom (previsível) ou ruim (atrasado)? Como você faria um
rollback do classificador em menos de um minuto?

## Para ir além

- Na UI do MLflow, mova o alias `champion` para uma versão anterior e reinicie um RAG.
  Com GPU (padrão, RTX 4090):

  ```bash
  docker compose -f compose.yaml -f compose.gpu.yaml restart rag-v1
  ```

  Sem GPU / API externa (alternativa):

  ```bash
  docker compose -f compose.yaml restart rag-v1
  ```
- Registre um prompt v2 diferente editando `PROMPTS["v2"]` em
  `src/llmops_recap/rag/prompts.py` e rodando o flow de treino da etapa 03 (ele registra os
  prompts; um template idêntico não gera versão nova).
