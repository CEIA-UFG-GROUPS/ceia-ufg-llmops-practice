# Etapa 02 — Feature Store (Feast)

[← Anterior](01-dados-dvc-validacao.md) · [Índice](../../README.md#etapas-da-aula) · [Próxima →](03-pipelines-prefect.md)

## Tema(s) do grupo

Feature Store (Feast).

## Conceito em 3 parágrafos

Uma **feature store** é o lugar único onde features são definidas, calculadas e servidas.
Ela resolve um problema clássico: o time calcula uma feature de um jeito no treino
(notebook, batch) e de outro jeito na produção (serviço online), e o modelo vê dados
diferentes nos dois momentos (*training-serving skew*). Com uma feature store, a definição
é uma só e existem duas "lojas": a **offline** (histórico, para treino) e a **online**
(baixa latência, para inferência).

No Feast, você declara uma **entidade** (a chave: aqui, `chunk_id`) e uma **FeatureView**
(quais features, de qual fonte, com qual validade). `feast apply` registra as definições;
`materialize` copia os valores mais recentes da loja offline (um parquet) para a online
(SQLite local). Na inferência, `get_online_features` busca as features de uma lista de
chaves em milissegundos.

No nosso RAG, as features são de **cada chunk** do corpus: tamanho (`n_chars`), frescor
(`freshness_days`, dias desde a última atualização do documento) e qualidade da fonte
(`source_quality`, um prior fixo por ferramenta: doc oficial de referência vale 0,9, um
README vale 0,6). O RAG usa essas features para **reordenar** os trechos que o Qdrant
devolveu: entre dois trechos quase igualmente parecidos com a pergunta, ganha o de fonte
melhor e mais recente.

## Comando

```bash
make etapa-02
```

Roda `scripts/etapa_02.py` (não precisa de Docker: o Feast aqui é local).

## O que observar

- **Seção 1**: a entidade `chunk` (chave `chunk_id`), a FeatureView `chunk_stats` com
  `n_chars`, `freshness_days` e `source_quality`, e a tabela de qualidade por fonte.
- **Seção 2**: `feast apply` + `materialize-incremental` terminando com "registry e online
  store atualizados".
- **Seção 3**: as features de 3 chunks lidas do online store, uma por fonte.
- **Seção 4**: o reranking. Os scores simulados do Qdrant (0,82, 0,81, 0,80, 0,79) e a
  ordem **depois** de aplicar
  `score' = score × (1 + 0,1 × source_quality) × (1 − min(freshness_days, 365) / 3650)`.
  Repare que fontes de qualidade 0,9 sobem e fontes de 0,5–0,6 descem.

## Onde está no código

- `feature_repo/feature_store.yaml`: projeto, registry e online store (SQLite).
- `feature_repo/definitions.py`: entidade, FeatureView e a tabela `SOURCE_QUALITY`.
- `src/llmops_recap/features/store.py`: cálculo das features, `materialize`,
  `get_online_stats` e `rerank`.
- `src/llmops_recap/rag/pipeline.py`: onde o RAG chama o rerank (e o pula se a feature
  store estiver fora).
- `scripts/etapa_02.py`: o roteiro desta etapa.

## Pergunta para pensar

O prior de qualidade por fonte é uma decisão humana fixa no código. Que sinal de produção
você usaria para **aprender** essa qualidade (cliques, notas dos usuários, nota do judge)?
E como evitaria que isso virasse um viés contra ferramentas com pouca documentação?

## Para ir além

- Mude o peso de uma fonte em `SOURCE_QUALITY`, rode `make etapa-02` de novo e veja a
  ordem mudar.
- Leia a doc do Feast que está no corpus v2 (`data/corpus/raw/v2/feast/concepts-overview.md`,
  depois do `dvc pull`).
- Os testes em `tests/features/test_features.py` exercitam apply, materialize e leitura
  online com um repo temporário.
