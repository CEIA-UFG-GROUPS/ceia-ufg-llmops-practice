# Etapa 10 — CI/CD para ML (GitHub Actions + CML)

[← Anterior](09-monitoramento-drift-evidently.md) · [Índice](../../README.md#etapas-da-aula) · [Próxima →](11-mcp-open-webui.md)

## Tema(s) do grupo

CI/CD for ML (GitHub Actions, CML).

## Conceito em 3 parágrafos

Em software, o CI responde "o código ainda funciona?". Em ML, a pergunta é maior: "o
**modelo** ainda é bom?". Uma mudança de prompt passa em todos os testes unitários e mesmo
assim pode derrubar a qualidade das respostas. Por isso o CI de ML roda, além dos testes, uma
**avaliação** e compara o resultado com um **baseline** versionado no repositório.

O fluxo da aula: você faz um **fork**, muda algo (por exemplo, o prompt v2) numa branch e
abre um **Pull Request**. O GitHub Actions roda dois jobs. **`test`**: `ruff` e
`pytest -m "not integration"`, sem Docker, GPU ou chave. **`eval`**: baixa o índice e o
golden set com DVC, avalia v1 e v2 com Qdrant em memória e MLflow em SQLite, e o script
`scripts/cml_report.py` monta uma tabela comparando com `reports/baseline_metrics.json` (⚠️
quando piorou além da tolerância). O **CML** publica essa tabela como **comentário no PR**:
a revisão de código passa a incluir a revisão de métricas.

Três detalhes reais de CI que valem a aula. Sem **secret** de API no fork, a avaliação roda
só o retrieval (hit@k), o relatório diz "Judge pulado" e o job **não falha** por isso. O
CML só consegue comentar em PRs **dentro do mesmo repositório**: num PR do seu fork para o
repositório original o token é só leitura, então abra o PR contra a `main` do **seu** fork
(o resumo do job mostra o relatório de qualquer forma). E os dados da avaliação vêm do
mesmo remote DVC público do setup: para o CI, o `dvc pull` é igual ao de qualquer aluno.

## Comando

```bash
make etapa-10
```

Roda `scripts/etapa_10.py`: explica o fluxo, gera **localmente** o mesmo relatório que o
CML comentaria (a partir dos `reports/metrics_v*.json` da etapa 04) e imprime os comandos
do PR. Não precisa de serviço, rede nem chave.

## O que observar

- **Seção 1**: o fluxo fork → PR → Actions → comentário.
- **Seção 2**: a tabela markdown com baseline × PR para v1 e v2 (hit@k, faithfulness,
  relevance, refusal accuracy, cada variante contra o seu baseline), com Δ e ✅ ou ⚠️. Sem a
  etapa 04, o script explica como gerar as métricas.
- **Seção 3**: os comandos para abrir o PR:
  `git checkout -b exp/prompt-v2`, editar `PROMPTS['v2']`, commit, push e
  `gh pr create --repo <seu-usuario>/<seu-fork> --base main`.
- **Seção 4**: como cadastrar o secret `OPENAI_API_KEY` (ou `GEMINI_API_KEY`) no fork.
- No GitHub (tela do monitor): a aba **Actions** do PR, os dois jobs e o comentário do CML.

## Onde está no código

- `.github/workflows/ci.yml`: os jobs `test` e `eval`, o `dvc pull` dos dados da avaliação,
  a escolha do provider pelos secrets disponíveis e o passo do CML.
- `scripts/cml_report.py`: a tabela e as tolerâncias (0,05 em hit@k e recusa; 0,25 nas
  notas do judge, que variam de execução para execução).
- `reports/baseline_metrics.json`: o baseline (v1 no topo, v2 em `variants.v2`).
- `tests/test_cml_report.py`.
- `scripts/etapa_10.py`: o roteiro desta etapa.

## Pergunta para pensar

O relatório compara cada variante com o **seu próprio** baseline (a v2 com
`variants.v2`). Assim, uma v2 que continue em 4,72 de relevância passa com ✅, embora esteja
0,28 abaixo da v1, mais que a tolerância de 0,25. Faz mais sentido comparar cada variante
consigo mesma ou com a versão que está em produção? Quem decide se uma piora de relevância
vale o ganho em recusa?

## Para ir além

- Faça o PR de verdade no seu fork e veja o comentário aparecer.
- Rode o relatório à mão:
  `uv run python scripts/cml_report.py --baseline reports/baseline_metrics.json --current reports/metrics_v1.json`.
- Leia a doc do CML que está no corpus (`data/corpus/raw/v1/cml/readme.md`) e pergunte ao
  RAG como publicar um gráfico no comentário.
