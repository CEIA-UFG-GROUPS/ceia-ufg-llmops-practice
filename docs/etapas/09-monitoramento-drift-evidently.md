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

Pré-requisito: a stack no ar, com o gateway gravando o log em
`runtime/logs/requests.jsonl`. Cada pergunta custa uma chamada ao LLM.

**Qual LLM responde aqui.** O gerador de tráfego roda no host mas só fala com o gateway
(`--gateway`, padrão http://localhost:8000); quem chama o LLM são os containers `rag-v1` e
`rag-v2`, com o `LLM_PROVIDER` do `.env`. Os comandos abaixo são os mesmos nos dois
caminhos.

**Com GPU (padrão, RTX 4090):** o Qwen do vLLM responde as 80 perguntas, sem custo de API
nem limite por minuto:

```bash
make up-gpu
```

**Sem GPU / API externa (alternativa):** cada pergunta é uma chamada à OpenAI ou ao Gemini
(o nível gratuito do Gemini tem limite por minuto: se faltar tempo, use `--n 20`, abaixo):

```bash
make up
```

O drift medido é do **retrieval** (`top_score`, `topic`), que não depende do LLM: as colunas
com drift devem ser as mesmas nos dois caminhos; só a `latency_ms` muda de perfil.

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
   `question_len` e `latency_ms` podem ou não aparecer. Depois abra o relatório no
   navegador:

   ```bash
   xdg-open reports/drift.html
   ```

Para encurtar, use `--n 20` nos passos 1 e 2 (o mínimo é 10 requisições válidas por janela):

```bash
uv run python -m llmops_recap.monitoring.traffic   --questions data/traffic/reference_questions.jsonl --n 20 --tag reference
uv run python -m llmops_recap.monitoring.traffic   --questions data/traffic/drift_questions.jsonl --n 20 --tag current
```

**Visão guiada (opcional):** faz os passos 1, 2 e 4 de uma vez.

```bash
uv run python scripts/etapa_09.py
```

Versão curta (20 perguntas por janela):

```bash
TRAFFIC_N=20 uv run python scripts/etapa_09.py
```

**Atalho / plano B:** roda essa visão guiada.

```bash
make etapa-09
```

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

- Teste o falso positivo: mande dois lotes de tráfego de referência com tags diferentes e
  compare um com o outro:

  ```bash
  uv run python -m llmops_recap.monitoring.traffic     --questions data/traffic/reference_questions.jsonl --n 40 --tag ref-a
  uv run python -m llmops_recap.monitoring.traffic     --questions data/traffic/reference_questions.jsonl --n 40 --tag ref-b --seed 1
  uv run python -m llmops_recap.monitoring.drift --reference-tag ref-a --current-tag ref-b
  ```

- O log acumula execuções anteriores com as mesmas tags. O `make reset` apaga o log (e os
  volumes); depois, suba a stack de novo. Com GPU (padrão):

  ```bash
  make reset && make up-gpu
  ```

  Sem GPU (alternativa):

  ```bash
  make reset && make up
  ```
