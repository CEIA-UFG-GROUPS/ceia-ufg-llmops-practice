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

## Comandos (na mão)

Nada aqui precisa de serviço, GPU nem chave. O passo 1 usa os `reports/metrics_v*.json` da
etapa 04, e por isso carrega o LLM que respondeu lá: com GPU (padrão), o Qwen local; na
alternativa sem GPU, a OpenAI ou o Gemini. O baseline commitado é do `gpt-4.1-mini`. O
hit@k compara bem nos dois casos; com as notas do Qwen, um ⚠️ em faithfulness, relevance
ou recusa pode ser só a troca de modelo, não uma piora do prompt (o campo `provider` de
cada JSON diz qual foi).

O CI, por outro lado, **não tem GPU**: o job `eval` sempre avalia com o provider de nuvem
cujo secret existir (`OPENAI_API_KEY` primeiro, depois `GEMINI_API_KEY`), e sem nenhum
secret roda só o retrieval.

1. Gere localmente o mesmo relatório que o CML comenta no PR:

   ```bash
   uv run python scripts/cml_report.py --baseline reports/baseline_metrics.json \
     --current reports/metrics_v1.json --current reports/metrics_v2.json
   ```

   Observe: uma tabela markdown por variante, baseline × PR, com Δ e ✅ ou ⚠️.

2. No seu fork, crie uma branch, mude o prompt v2 e abra o PR **contra a `main` do seu
   fork** (edite `PROMPTS["v2"]` em `src/llmops_recap/rag/prompts.py` entre o primeiro e o
   segundo comando):

   ```bash
   git checkout -b exp/prompt-v2
   git commit -am "feat: tweak prompt v2"
   git push -u origin exp/prompt-v2
   gh pr create --fill --base main --repo <seu-usuario>/ceia-ufg-llmops-practice
   ```

3. Acompanhe os jobs `test` e `eval` e leia o comentário do CML:

   ```bash
   gh pr checks --watch
   gh pr view --comments
   ```

4. Opcional: cadastre uma chave de nuvem como secret do fork, para o judge rodar no CI
   (sem ela, o relatório diz "Judge pulado" e o job não falha). Aqui não existe caminho
   com GPU: o runner do GitHub não tem placa, então o vLLM do seu `.env` não serve. Com
   OpenAI (o CI usa esta se as duas existirem):

   ```bash
   gh secret set OPENAI_API_KEY --repo <seu-usuario>/ceia-ufg-llmops-practice
   ```

   Ou com Gemini:

   ```bash
   gh secret set GEMINI_API_KEY --repo <seu-usuario>/ceia-ufg-llmops-practice
   ```

**Visão guiada (opcional):** explica o fluxo, gera o relatório do passo 1 e imprime estes
comandos.

```bash
uv run python scripts/etapa_10.py
```

**Atalho / plano B:** roda essa visão guiada.

```bash
make etapa-10
```

## O que observar

- A tabela do passo 1: hit@k, faithfulness, relevance e refusal accuracy, cada variante
  contra o seu baseline. Sem a etapa 04, faltam os `metrics_v*.json`: use a tela do monitor.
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
- Rode no seu terminal o que o job `test` roda (sem GPU, chave nem serviço):

  ```bash
  uv run ruff check .
  uv run pytest -m "not integration"
  ```
- Leia a doc do CML que está no corpus (`data/corpus/raw/v1/cml/readme.md`) e pergunte ao
  RAG como publicar um gráfico no comentário.
