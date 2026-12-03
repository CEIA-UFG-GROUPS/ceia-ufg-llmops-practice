# Etapa 09 — Monitoramento e data drift (Evidently)

[← Anterior](08-estrategias-deploy-gateway.md) · [Índice](../../README.md#etapas-da-aula) · [Próxima →](10-cicd-github-actions-cml.md)

## Tema(s) do grupo

Monitoramento de modelos · Data drift (Evidently).

## Conceito em 3 parágrafos

Um modelo em produção não quebra com stack trace: ele **piora em silêncio**. O mundo muda,
os usuários começam a perguntar coisas que o sistema não conhece, e as respostas ficam
piores sem nenhum erro HTTP. **Monitorar** é observar sinais que antecipam essa piora. O
mais clássico é o **data drift**: a distribuição dos dados de entrada (ou de sinais
derivados deles) hoje é diferente da distribuição de uma janela de **referência**?

Num RAG não temos rótulo em tempo real, mas temos sinais baratos que o gateway já grava em
`runtime/logs/requests.jsonl`: o **tópico** previsto, o tamanho da pergunta, a latência e,
principalmente, o **`top_score`**, a similaridade do melhor trecho recuperado. Se os
usuários passam a perguntar sobre ferramentas que não estão no corpus, o retrieval não acha
nada parecido e o `top_score` cai, antes que alguém reclame da resposta.

O **Evidently** compara as duas janelas coluna a coluna com testes estatísticos (para
colunas numéricas, testes de distribuição; para categóricas como `topic`, testes como o
qui-quadrado) e gera um relatório HTML. Nesta etapa geramos os dois tráfegos de propósito:
uma janela de **referência** com perguntas sobre a documentação indexada e uma janela
**atual** com perguntas sobre Terraform, Spark, LangChain, Airflow, Kafka, dbt (nada disso
está no corpus).

## Comandos (na mão)

Pré-requisito: a stack no ar (`make up`), com o gateway gravando o log em
`runtime/logs/requests.jsonl`. Cada pergunta custa uma chamada ao LLM.

1. Tráfego de **referência**: 40 perguntas sobre a documentação indexada, com a tag
   `reference` (header `X-Traffic-Tag`, gravado no log como `traffic_tag`):

   ```bash
   uv run python -m llmops_recap.monitoring.traffic \
     --questions data/traffic/reference_questions.jsonl --n 40 --tag reference
   ```

   Observe: o contador `[reference] 40/40 enviadas, 40 com HTTP 200`.

2. Tráfego **atual**, com drift: 40 perguntas fora do corpus (Terraform, Spark, LangChain,
   Airflow, Kafka, dbt), com a tag `current`:

   ```bash
   uv run python -m llmops_recap.monitoring.traffic \
     --questions data/traffic/drift_questions.jsonl --n 40 --tag current
   ```

3. Olhe uma linha do log: é tudo o que o monitoramento tem.

   ```bash
   tail -n 1 runtime/logs/requests.jsonl
   ```

   Observe: `topic`, `question_len`, `top_score`, `latency_ms`, `status` e
   `"traffic_tag": "current"`.

4. Compare as duas janelas com o Evidently e gere o relatório HTML:

   ```bash
   uv run python -m llmops_recap.monitoring.drift --out reports/drift.html
   ```

   Observe: `DRIFT DETECTADO; colunas com drift: topic, top_score` (as esperadas).
   `question_len` e `latency_ms` podem ou não aparecer. Depois abra `reports/drift.html` no
   navegador (`xdg-open reports/drift.html`).

Para encurtar, use `--n 20` nos passos 1 e 2 (o mínimo é 10 requisições válidas por janela).

**Visão guiada (opcional):** `uv run python scripts/etapa_09.py` faz os passos 1, 2 e 4 de
uma vez (`TRAFFIC_N=20` encurta).

**Atalho / plano B:** `make etapa-09` roda essa visão guiada.

## O que observar

- No relatório, por coluna, as distribuições sobrepostas de referência e atual e o teste
  usado. Na coluna `top_score`, a janela atual fica bem mais baixa: o retrieval não acha
  nada parecido.
- O log acumula execuções anteriores com as mesmas tags: rodar de novo soma amostras.

**Cuidado ao interpretar:** o teste de `topic` é sensível. Com poucas dezenas de amostras e
13 categorias, até duas amostras aleatórias do **mesmo** tráfego podem acusar drift em
`topic`. O sinal mais confiável aqui é o `top_score`. Drift é um alarme para investigar, não
um veredito.

## Onde está no código

- `src/llmops_recap/monitoring/traffic.py`: o gerador de tráfego com tag.
- `src/llmops_recap/monitoring/drift.py`: janelas (só respostas primárias com HTTP 200),
  `DataDriftPreset` do Evidently e o resumo.
- `src/llmops_recap/gateway/app.py`: o `log_entry`, que define as colunas do log.
- `data/traffic/reference_questions.jsonl` e `data/traffic/drift_questions.jsonl`: as
  perguntas dos dois tráfegos.
- `tests/monitoring/test_drift.py` e `tests/monitoring/test_traffic.py`.

## Pergunta para pensar

Drift detectado. E agora? Que ação você tomaria se o drift viesse de usuários perguntando
sobre ferramentas novas (atualizar o corpus? recusar melhor?) e qual tomaria se viesse de
uma mudança no embedder? Quem deveria ser avisado e com que limiar, para não virar alarme
que todo mundo ignora?

## Para ir além

- Teste o falso positivo: mande dois lotes de tráfego de referência com tags diferentes
  (o passo 1 com `--tag ref-a` e de novo com `--tag ref-b --seed 1`) e compare com
  `uv run python -m llmops_recap.monitoring.drift --reference-tag ref-a --current-tag ref-b`.
- O log acumula execuções anteriores com as mesmas tags; `make reset` apaga o log (e os
  volumes).
