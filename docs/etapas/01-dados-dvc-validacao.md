# Etapa 01 — Dados versionados (DVC) e validação (Great Expectations + Pytest)

[← Anterior](00-visao-geral-setup.md) · [Índice](../../README.md#etapas-da-aula) · [Próxima →](02-feature-store-feast.md)

## Tema(s) do grupo

Data Version Control (DVC) · Validação de dados e testes (Great Expectations, Pytest).

## Conceito em 3 parágrafos

O git não foi feito para arquivos grandes nem para dados que mudam inteiros. O **DVC**
resolve isso guardando no git só um **ponteiro** pequeno (`.dvc`, com hash md5, tamanho e
número de arquivos) e mandando os dados para um **remote** (aqui, um Hugging Face Dataset
público via HTTP, e um MinIO local para praticar `dvc push`). Quem clona o repo roda
`dvc pull` e recebe exatamente os bytes que aquele commit referencia: o dado passa a ter
versão junto com o código.

Nosso corpus tem duas versões: **v1** (22 documentos, 11 tópicos) e **v2** (30 documentos),
que adiciona docs de vLLM (serving) e Feast (feature store), uma página nova do Prefect e
uma versão mais nova da especificação do MCP. Trocar de v1 para v2 é trocar de ponteiro,
e o histórico do git diz qual versão de dados cada modelo usou.

Dado versionado ainda pode estar **errado**. Antes de indexar, os chunks passam por um
**contrato de dados** escrito com **Great Expectations**: `chunk_id` não nulo e único,
texto entre 50 e 2000 caracteres, `topic` dentro dos 13 slugs válidos e `lang` em `en`/`pt`.
Se uma expectativa falha, o pipeline para (etapa 03). E o próprio contrato tem testes em
**Pytest**, que injetam dados ruins de propósito para provar que a validação pega o erro.

## Comando

```bash
make etapa-01
```

Executa `uv run dvc pull`, os testes de `tests/validation` e `scripts/etapa_01.py`.

> Se o `dvc pull` falhar (sem rede ou Hugging Face fora do ar) mas os
> dados já estiverem na máquina (o `make doctor` mostrou "Dados do DVC" ✅), rode o resto à
> mão: `uv run pytest tests/validation -v && uv run python scripts/etapa_01.py`.

## O que observar

- **Pytest**: os testes de validação passando (cada um quebra os dados de um jeito e
  confere que a falha nomeia a coluna certa).
- **Seção 1**: os ponteiros `data/corpus/raw/v1.dvc` e `data/corpus/raw/v2.dvc`, com md5,
  24 e 32 arquivos (os documentos mais o manifesto de tópicos e as procedências, como
  `data/corpus/raw/v1/manifest.json`).
- **Seção 2**: o diff v1 → v2 no estilo `dvc diff`: arquivos adicionados (vllm, feast,
  `prefect/tasks.mdx`), modificado (`mcp/architecture.mdx`) e os tópicos novos
  `feature-store` e `serving`.
- **Seção 3**: `data/corpus/chunks.parquet` com 251 chunks, 22 arquivos, 11 tópicos; a lista
  de expectativas e **"Resultado: APROVADO"**.
- Abra `data/corpus/raw/v1.dvc` no editor: é só isso que está no git.

## Onde está no código

- `.dvc/config`: remotes `public` (HTTP, padrão) e `minio` (S3 local).
- `data/corpus/raw/v1.dvc`, `data/corpus/raw/v2.dvc`, `data/corpus/chunks.parquet.dvc`:
  os ponteiros.
- `src/llmops_recap/ingest/chunking.py`: corta por títulos e depois em janelas com
  sobreposição.
- `src/llmops_recap/ingest/corpus.py`: carrega uma versão do corpus em chunks.
- `src/llmops_recap/validation/expectations.py`: o contrato (GX 1.x, contexto em memória).
- `tests/validation/test_expectations.py`: os testes do contrato.
- `scripts/etapa_01.py`: o roteiro desta etapa.

## Pergunta para pensar

Se um colega trocar um arquivo do corpus sem rodar `dvc add`, o que o `git status` mostra?
E o `dvc status`? Qual dos dois protege você de treinar com dados diferentes dos do
experimento registrado?

## Para ir além

- Pratique o push no remote local: `uv run dvc push -r minio` e veja o bucket `dvc` no
  console do MinIO (http://localhost:9001, `minioadmin` / `minioadmin`).
- Quebre o contrato de propósito: em `tests/validation/test_expectations.py`, crie um teste
  com um tópico inventado (`"devops"`) e veja a mensagem de falha nomeando a coluna `topic`.
- Créditos e licenças de cada documento: [SOURCES.md](../../data/corpus/raw/SOURCES.md).
