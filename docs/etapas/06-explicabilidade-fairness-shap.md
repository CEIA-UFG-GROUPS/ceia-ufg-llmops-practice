# Etapa 06 — Explicabilidade e fairness (SHAP)

[← Anterior](05-model-registry.md) · [Índice](../../README.md#etapas-da-aula) · [Próxima →](07-serving-vllm.md)

## Tema(s) do grupo

Explainability · Fairness.

## Conceito em 3 parágrafos

O RAG tem um modelo auxiliar treinado por nós: um **classificador de tópico** (TF-IDF de
palavras e de pedaços de caracteres + regressão logística) que lê a pergunta e prevê um dos
13 temas do grupo. Quando ele está confiante (probabilidade ≥ 0,6), a busca no Qdrant é
filtrada por esse tema. Ele foi treinado com **627 perguntas em português**, geradas por LLM
e revisadas, cerca de 48 por tema.

**Explicabilidade** é responder "por que o modelo decidiu isso?". O **SHAP** distribui a
decisão entre as entradas: cada palavra recebe um valor positivo (empurrou para o tópico
previsto) ou negativo (puxou contra). Num modelo linear isso é exato e barato. O exemplo
da aula: "Qual a diferença entre um Deployment e um StatefulSet?" é sobre **Kubernetes**,
mas o modelo prevê **deploy-strategies**, e o SHAP mostra o culpado: a palavra
"deployment", que se parece com o vocabulário de releases ("deploy"). O erro deixa de ser
mistério e vira uma hipótese testável (faltam exemplos de objetos do Kubernetes no treino).

**Fairness** aqui é sobre os grupos de dados, não sobre pessoas: o modelo é igualmente bom
para todos os temas? Medimos o **fairness gap**, a diferença de acurácia entre o melhor e o
pior tópico. A acurácia geral é ~0,857, mas o gap é **0,40**: `dvc` acerta tudo e `cicd`
fica bem para trás. Uma média alta esconde um grupo mal atendido, e é por isso que o gap é
registrado no MLflow junto com a acurácia.

## Comandos (na mão)

Roda localmente, sem Docker, MLflow, GPU nem LLM: os comandos são os mesmos com
`make up-gpu` (padrão) e com `make up` (alternativa).

1. Treine o classificador, meça a acurácia por tópico, explique duas perguntas com SHAP e
   salve o resumo global:

   ```bash
   uv run python -m llmops_recap.classifier.train --shap-png reports/shap_summary.png
   ```

   Observe: os números descritos abaixo, na ordem em que aparecem.

2. Abra o gráfico gerado (ou abra o arquivo pelo editor):

   ```bash
   xdg-open reports/shap_summary.png
   ```

**Atalho / plano B:** roda o passo 1.

```bash
make etapa-06
```

## O que observar

- "Dados: 627 perguntas (treino 501, teste 126)".
- A acurácia geral (~0,857), a **acurácia por tópico** ordenada e a linha
  `melhor tópico = dvc, pior tópico = cicd` com `fairness_gap = 0.400`.
- As duas perguntas de exemplo, o tópico previsto, a probabilidade e as palavras com maior
  contribuição SHAP:
  - "Como faço rollback se a versão canary aumentar a taxa de erro?" → `deploy-strategies`
    com probabilidade 0,58 (acerto, com "rollback" +0,87 e "canary" +0,79 no topo). Repare:
    0,58 fica **abaixo** do limiar de 0,6, então nem esta pergunta filtraria a busca;
  - "Qual a diferença entre um Deployment e um StatefulSet?" → `deploy-strategies` com
    probabilidade 0,28 (erro: é Kubernetes), com "deployment" (+1,13) muito à frente de
    todo o resto.
- Na acurácia por tópico, `dvc`, `mcp` e `model-registry` empatam em 1,0; `cicd` (0,6),
  `data-validation` e `experiment-tracking` (0,7) puxam a média para baixo.
- O arquivo `reports/shap_summary.png`: as features que mais pesam no conjunto de teste.

## Onde está no código

- `src/llmops_recap/classifier/train.py`: o pipeline sklearn, a avaliação por tópico e o
  fairness gap.
- `src/llmops_recap/classifier/explain.py`: o `LinearExplainer` e como os n-gramas de
  caracteres são devolvidos às palavras da pergunta.
- `src/llmops_recap/rag/pipeline.py`: o limiar `TOPIC_MIN_PROBA = 0.6` do filtro.
- `scripts/gen_topic_data.py`: como as perguntas de treino foram geradas.
- `tests/classifier/test_classifier.py`.

## Pergunta para pensar

O classificador só viu perguntas em **português**, mas 29 das 48 perguntas do golden set
(e boa parte do tráfego real) estão em **inglês**. Em inglês, a probabilidade quase nunca
passa de 0,6 (e, como você viu, nem sempre passa em português), então o filtro por tópico
praticamente não entra e o RAG busca no corpus inteiro. Isso é um bug, uma proteção ou um
problema de fairness entre idiomas? Como você mediria o impacto (dica: avaliar o hit@k com
e sem o filtro, separado por idioma)?

## Para ir além

- Teste perguntas suas no Python:
  `from llmops_recap.classifier.train import predict_topic` com um modelo treinado (veja o
  `main` de `src/llmops_recap/classifier/train.py`).
- Acrescente perguntas de Kubernetes sobre objetos (`Deployment`, `StatefulSet`,
  `DaemonSet`) aos dados de treino e veja se o exemplo passa a acertar e se o gap muda.
