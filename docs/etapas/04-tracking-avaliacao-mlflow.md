# Etapa 04 — Experiment tracking e avaliação do RAG (MLflow)

[← Anterior](03-pipelines-prefect.md) · [Índice](../../README.md#etapas-da-aula) · [Próxima →](05-model-registry.md)

## Tema(s) do grupo

Experiment tracking (MLflow) · Avaliação de modelos (aplicada a RAG).

## Conceito em 3 parágrafos

**Experiment tracking** é o caderno de laboratório do ML: para cada execução, registrar
os **parâmetros** (o que você mudou), as **métricas** (o que aconteceu) e os **artefatos**
(arquivos gerados). Sem isso, "aquele prompt que funcionava melhor semana passada" se perde.
No MLflow, execuções (*runs*) ficam agrupadas em *experiments* e podem ser comparadas lado a
lado na UI.

Avaliar um RAG é avaliar duas coisas. O **retrieval**: o trecho certo veio? Medimos com
**hit@k** (fração das perguntas em que pelo menos uma das fontes esperadas está entre os k=5
trechos recuperados). A **geração**: a resposta é boa? Aqui não há rótulo exato, então
usamos **LLM-as-judge**: outro chamado ao LLM dá notas de 1 a 5 para **fidelidade** (a
resposta só diz o que está no contexto?) e **relevância** (responde à pergunta?), e marca se
a resposta foi uma **recusa**. O *golden set* tem 48 perguntas: 43 que o corpus responde e
5 propositalmente **fora do corpus** (Terraform, LangChain, Airflow, Spark, Kafka), em que o
certo é dizer "não sei" (`refusal_accuracy`).

As variantes v1 e v2 usam o mesmo índice e o mesmo LLM e diferem **só pelo prompt**: o v1
diz "responda usando o contexto"; o v2 exige citar as passagens `[n]` e recusar quando a
resposta não está no contexto. O baseline commitado mostra o trade-off: a v2 acerta **100%
das recusas** (v1: 0%), mas a relevância cai de 5,0 para 4,72, porque nas perguntas que
precisam juntar **duas** docs ela às vezes prefere recusar ou responder pela metade. Não
existe "melhor" sem dizer para quê.

## Comandos (na mão)

Pré-requisito: a stack no ar (`make up`). Cada variante faz ~96 chamadas ao LLM (48
respostas + 48 julgamentos): leva alguns minutos. Bom momento para explicar as métricas
enquanto roda.

1. Mesmo terminal da etapa 03? O `PREFECT_API_URL` já está definido. Senão:

   ```bash
   export PREFECT_API_URL=http://localhost:4200/api
   ```

2. Avalie a variante v1 e depois a v2 (o mesmo flow `avaliacao-rag`, mudando só `--variant`):

   ```bash
   uv run python -m llmops_recap.pipelines.flows evaluate --variant v1
   uv run python -m llmops_recap.pipelines.flows evaluate --variant v2
   ```

   Observe: ao fim de cada uma, o JSON com `hit_at_k`, `faithfulness`, `relevance` e
   `refusal_accuracy`.

3. Veja o que ficou no disco para a etapa 10:

   ```bash
   cat reports/metrics_v2.json
   ```

**Atalho / plano B:** `make etapa-04` (roda as duas avaliações em sequência).

## O que observar

- No terminal, ao fim de cada variante, as métricas (`hit_at_k`, `faithfulness`,
  `relevance`, `refusal_accuracy`).
- **MLflow** (http://localhost:5000) → Experiments → `rag-eval`: os runs `eval-v1` e
  `eval-v2`. Selecione os dois e clique em **Compare**:
  - params: `variant`, `provider`, `model`, `prompt_sha` (o hash do prompt usado), `k`;
  - métricas: compare `refusal_accuracy` e `relevance` entre v1 e v2;
  - artefato: o JSON das métricas.
- **Prefect** (http://localhost:4200): os flow runs `avaliacao-v1` e `avaliacao-v2`.
- Os arquivos `reports/metrics_v1.json` e `reports/metrics_v2.json` (usados na etapa 10).
- Compare com o baseline commitado, `reports/baseline_metrics.json`: hit@k 0,977 nas duas;
  fidelidade 4,95 (v1) e 4,98 (v2); relevância 5,0 e 4,72; recusa 0,0 e 1,0. Seus números
  podem variar um pouco (o judge também é um LLM).

## Onde está no código

- `src/llmops_recap/evaluation/evaluate.py`: hit@k, recusa, agregação e o log no MLflow.
- `src/llmops_recap/evaluation/judge.py`: o prompt do juiz e o parse das notas.
- `src/llmops_recap/rag/prompts.py`: os prompts v1 e v2 (a única diferença entre as
  variantes).
- `src/llmops_recap/pipelines/flows.py`: o `evaluation_flow`.
- `tests/evaluation/test_evaluate.py`: a avaliação com RAG e juiz falsos.

## Pergunta para pensar

Se o mesmo LLM gera a resposta e dá a nota, o juiz é imparcial? Que vieses você esperaria
(respostas longas, respostas no estilo do próprio modelo)? Como validaria o juiz contra
notas humanas?

## Para ir além

- Use outro modelo como juiz: `JUDGE_MODEL=gpt-4.1` no `.env`.
- Sem Docker e sem servidor MLflow:
  `uv run python -m llmops_recap.evaluation.evaluate --variant v2 --qdrant memory --mlflow-uri sqlite:///runtime/mlflow.db`.
- Sem chave de API, a avaliação roda só o retrieval (hit@k) e marca `judge_skipped`: é o
  que acontece no CI de um fork sem secret (etapa 10).
