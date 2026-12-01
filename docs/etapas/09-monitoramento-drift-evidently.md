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

## Comando

```bash
make etapa-09
```

Roda `scripts/etapa_09.py`: 40 perguntas de referência + 40 fora do corpus pelo gateway
(80 chamadas ao LLM) e o relatório do Evidently. Para encurtar: `TRAFFIC_N=20 make etapa-09`
(o mínimo é 10 requisições válidas por janela).

## O que observar

- **Seções 1 e 2**: o tráfego sendo enviado com as tags `reference` e `current` (header
  `X-Traffic-Tag`, gravado no log como `traffic_tag`).
- **Seção 3**: `Resultado: DRIFT DETECTADO` com `Colunas com drift: topic, top_score` (as
  esperadas). `question_len` e `latency_ms` podem ou não aparecer.
- Abra `reports/drift.html` no navegador (o script imprime o caminho completo): veja, por
  coluna, as distribuições sobrepostas de referência e atual e o teste usado.
- Abra também `runtime/logs/requests.jsonl` e olhe uma linha: é tudo o que o monitoramento
  tem.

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

- Gere o relatório de novo, sem mandar tráfego:
  `uv run python -m llmops_recap.monitoring.drift --out reports/drift.html`.
- Teste o falso positivo: mande dois lotes de tráfego de referência com tags diferentes
  (`python -m llmops_recap.monitoring.traffic --tag ref-a ...` e `--tag ref-b`) e compare
  com `--reference-tag ref-a --current-tag ref-b`.
- O log acumula execuções anteriores com as mesmas tags; `make reset` apaga o log (e os
  volumes).
