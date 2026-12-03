# Roteiro do monitor

Guia de quem conduz a aula (1h20, tour guiado, sem slides) e dos monitores de apoio. Os
alunos acompanham pelo [README](README.md) e pelas páginas de [docs/etapas](docs/etapas/).
A ideia é o formato "teoria junto da prática": rode os comandos, e explique o conceito
**enquanto** a saída aparece, apontando para a tela.

Da etapa 01 em diante, o condutor **digita ou cola os comandos da seção "Comandos (na mão)"**
da página de cada etapa: são as ferramentas de verdade (`dvc`, `feast`, `curl` na API do
MLflow, do vLLM e do gateway...), não um script que esconde tudo. A infraestrutura
(`make up-gpu`, `make ps`, `make down`) continua no `make`. Cada etapa ainda tem um `make etapa-NN`,
que roda a etapa inteira de uma vez: é o **atalho de quem se perdeu** (aluno que errou um
comando roda o atalho e acompanha a partir dali).

O caminho **padrão** da aula é a máquina com **RTX 4090**: `make up-gpu`, `.env` com
`LLM_PROVIDER=vllm` (o padrão do `.env.example`) e o Qwen2.5-7B-Instruct-AWQ local
respondendo tudo, sem chave. A **alternativa** é o notebook sem GPU: `make up` e
`LLM_PROVIDER=openai` ou `gemini` com chave. As páginas das etapas trazem os dois caminhos
em blocos separados, o padrão primeiro.

## Papéis

- **Monitor condutor:** compartilha a tela (máquina com RTX 4090, stack com `make up-gpu`),
  cola os comandos de cada página de etapa (deixe as páginas abertas numa aba) e faz as
  falas. Não resolve problema individual ao vivo.
- **Monitores de apoio:** circulam, resolvem problemas de ambiente (seção
  [Plano B geral](#plano-b-geral)) e um deles **cuida do relógio**, avisando o condutor nos
  checkpoints.
- Aluno com problema que não se resolve em 2 minutos **passa a assistir a tela do
  condutor** e volta na etapa seguinte. Ninguém fica para trás tentando consertar.

## Tempos

| Nº | Etapa | Temas | Min | Termina em |
|---|---|---|---:|---:|
| 00 | Setup / visão geral | — | 5 | 0:05 |
| 01 | Dados: DVC + Great Expectations/Pytest | DVC, validação | 8 | 0:13 |
| 02 | Feature Store | Feast | 5 | 0:18 |
| 03 | Pipelines de indexação e treino | Prefect | 8 | 0:26 |
| 04 | Experiment tracking + avaliação | MLflow | 8 | 0:34 |
| 05 | Model Registry | MLflow Registry | 4 | 0:38 |
| 06 | Explainability e Fairness | SHAP | 5 | 0:43 |
| 07 | Servindo modelos pesados | vLLM | 5 | 0:48 |
| 08 | Estratégias de deploy | Gateway | 8 | 0:56 |
| 09 | Monitoramento e drift | Evidently | 6 | 1:02 |
| 10 | CI/CD for ML | GitHub Actions + CML | 6 | 1:08 |
| 11 | Grand finale: MCP + Open WebUI | MCP | 8 | 1:16 |
| B | Bônus Kubernetes | kind | casa | — |

Folga: ~4 min. Os minutos são os mesmos do roteiro com `make etapa-NN`: digitar os
comandos custa tempo, então cada etapa tem **2 a 5 comandos** e, se apertar, corte
comandos (os checkpoints abaixo dizem quais), não minutos. As etapas que chamam o LLM muitas
vezes são as que estouram: **04** (~190 chamadas) e **09** (80). A **08** na mão faz só ~12
chamadas (o script guiado fazia ~56), o que compensa o tempo de digitar os `curl`. Os
tempos de execução reais ainda precisam ser medidos no ensaio (checklist no fim).

## Checkpoints de tempo

| Ao terminar | Previsto | Se passou de | Corte |
|---|---:|---:|---|
| Etapa 01 | 0:13 | 0:16 | Na 02, pule os passos 2 a 4 e rode só o atalho `make etapa-02`, mostrando a seção 4 (rerank). |
| Etapa 03 | 0:26 | 0:30 | Na 04, não espere a avaliação: mostre o Compare do MLflow pré-rodado na sua máquina e siga para a 05 enquanto os alunos terminam. |
| Etapa 05 | 0:38 | 0:40 | Na 08, **pule o passo 3** (blue-green e shadow) e explique as duas estratégias pelo código de `src/llmops_recap/gateway/routing.py`; não esqueça o passo 5 (restaurar a configuração). |
| Etapa 07 | 0:48 | 0:52 | Na 09, use `--n 20` nos passos 1 e 2 (40 chamadas em vez de 80) e pule o passo 3. |
| Etapa 09 | 1:02 | 1:06 | Na 10, rode só o passo 1 (a tabela) e mostre o PR já aberto no GitHub; pule os passos 2 a 4. |
| Etapa 10 | 1:08 | 1:12 | Na 11, pule os passos 1 e 2 e vá direto ao Open WebUI (passos 3 e 4). |

Se tudo atrasar muito: a etapa 11 **não se corta**. É o fechamento que amarra a aula.
Corte de 06 e 07 antes (as duas cabem em 2 minutos de fala cada, olhando a saída na tela).
Em qualquer etapa, o atalho `make etapa-NN` é o corte de último recurso: roda tudo sem
digitar.

## Antes da aula

**Uma semana antes (grupo de monitores)**

- [ ] Se algum dado versionado mudou, republicar o store do DVC
      (`scripts/publish_dvc_store.sh`, ver "Para mantenedores" no [README](README.md)) e
      conferir `uv run dvc pull -r public` num clone limpo.
- [ ] Fazer o ensaio completo (checklist abaixo) numa máquina com 4090 e num notebook sem GPU.
- [ ] Mandar para a turma: "clone o repo e rode os comandos abaixo; traga o doctor verde.
      Na máquina com GPU o `.env` padrão já serve; sem GPU, troque o `LLM_PROVIDER` e
      preencha a chave (blocos `dotenv` do README)":

      ```bash
      cp .env.example .env
      make setup
      make doctor
      ```
- [ ] Preparar no GitHub um fork com um PR já aberto mudando o prompt v2, com o comentário
      do CML visível (para a etapa 10).

**No dia, 30 minutos antes**

- [ ] Máquina do condutor: `make up-gpu`, `make etapa-00` verde, vLLM `healthy` em `make ps`.
- [ ] Rodar `make etapa-04` uma vez na máquina do condutor (deixa o Compare do MLflow pronto
      para o plano B).
- [ ] Abas abertas: MLflow (5000), Prefect (4200), Qdrant (6333/dashboard), gateway
      (8000/docs), Open WebUI (3000), o PR do fork no GitHub.
- [ ] Alunos com GPU (padrão, RTX 4090):

      ```bash
      make up-gpu
      make etapa-00
      ```

      Alunos sem GPU (alternativa), com o `.env` já na nuvem:

      ```bash
      make up
      make etapa-00
      ```

      O primeiro `make up-gpu` baixa ~5,5 GB do Qwen (até 15 min); o primeiro start em CPU
      pode levar alguns minutos parado em "Waiting" (BGE-M3 carregando): é normal.
- [ ] Ter chaves de nuvem (OpenAI e Gemini) à mão para o plano B do provider: se o vLLM de
      uma máquina não subir, ela passa para a alternativa.

## Plano B geral

| Problema | O que fazer |
|---|---|
| vLLM não sobe ou não responde (RAG responde 503 nomeando o provider `vllm`) | Ver o estado e o log do `vllm` ([B1](#b1-vllm-ou-provider-falhou)). Primeiro start: esperar o download (~5,5 GB). Se não resolver, passar a máquina para a alternativa de nuvem e recriar o RAG ([B1](#b1-vllm-ou-provider-falhou)). |
| API externa caiu, chave inválida, sem cota | Trocar de provider no `.env` e recriar só o RAG ([B1](#b1-vllm-ou-provider-falhou)). Em CPU leva alguns minutos (BGE-M3): o aluno assiste a tela enquanto isso. Scripts no host (etapa 04) leem o `.env` na hora. |
| Sem GPU | Alternativa: `make up` + provider de nuvem ([B2](#b2-sem-gpu)). Etapa 07: assistir. |
| Serviço não sobe | `make ps` e o log do serviço; porta ocupada: `make doctor` mostra qual. Último recurso: reset e subir de novo, que apaga volumes e refaz o bootstrap ([B3](#b3-serviço-não-sobe)). |
| Gateway inacessível nas etapas 08/09 | `make ps`: gateway depende de `rag-v1` e `rag-v2` saudáveis. Se um RAG caiu, ver o log dele ([B3](#b3-serviço-não-sobe)). |
| MLflow fora (etapas 03–05) | Reiniciar o `mlflow` ([B4](#b4-mlflow-fora)); o RAG continua respondendo com o prompt local enquanto isso. |
| Aluno sem GPU e sem chave | Acompanha pela tela do condutor; as etapas 01, 02, 03, 05, 06, 10 (passo 1) e 11 (passo 1) rodam sem LLM. Com GPU, ninguém precisa de chave. |
| Aluno errou ou pulou um comando | Rode o atalho `make etapa-NN` daquela etapa e acompanhe a partir da próxima. |

A tabela resume; os comandos para copiar estão abaixo. Use sempre o mesmo conjunto de `-f`
com que a stack subiu: recriar um RAG só com `compose.yaml` numa máquina com GPU o põe de
volta em CPU.

### B1. vLLM ou provider falhou

Com GPU (padrão, RTX 4090), veja o estado e o log do vLLM:

```bash
docker compose -f compose.yaml -f compose.gpu.yaml ps vllm
docker compose -f compose.yaml -f compose.gpu.yaml logs --tail 50 vllm
```

Para trocar de provider, edite o `.env`. Volta ao padrão (vLLM local):

```dotenv
LLM_PROVIDER=vllm
```

Ou passa para a nuvem (alternativa), com OpenAI ou com Gemini:

```dotenv
LLM_PROVIDER=openai
OPENAI_API_KEY=sua-chave-openai
```

```dotenv
LLM_PROVIDER=gemini
GEMINI_API_KEY=sua-chave-gemini
```

Depois recrie só o RAG. Máquina com GPU (padrão):

```bash
docker compose -f compose.yaml -f compose.gpu.yaml up -d rag-v1 rag-v2
```

Máquina sem GPU (alternativa):

```bash
docker compose -f compose.yaml up -d rag-v1 rag-v2
```

### B2. Sem GPU

`.env` com um provider de nuvem (blocos `dotenv` do B1) e a stack em CPU:

```bash
make up
```

### B3. Serviço não sobe

Com GPU (padrão):

```bash
make ps
docker compose -f compose.yaml -f compose.gpu.yaml logs rag-v1
make doctor
```

Sem GPU (alternativa):

```bash
make ps
docker compose -f compose.yaml logs rag-v1
make doctor
```

Último recurso (apaga os volumes e refaz o bootstrap). Com GPU (padrão):

```bash
make reset && make up-gpu
```

Sem GPU (alternativa):

```bash
make reset && make up
```

### B4. MLflow fora

Com GPU (padrão):

```bash
docker compose -f compose.yaml -f compose.gpu.yaml restart mlflow
```

Sem GPU (alternativa):

```bash
docker compose -f compose.yaml restart mlflow
```

---

## Etapa 00 — Visão geral (5 min)

**Fala-chave:** "Hoje a gente não escreve código: vamos operar um sistema inteiro, um
assistente que responde perguntas sobre a documentação das ferramentas que estudamos. Cada
etapa liga uma peça desse sistema a um tema do grupo. E o LLM é trocável: aqui ele roda
local, na 4090, mas pode ser OpenAI ou Gemini mudando uma variável."

**Comando:** `make etapa-00` (com a stack do `make up-gpu`; sem GPU, do `make up`).

**Na tela:** o doctor verde (com `LLM provider 'vllm'` respondendo na 4090); a tabela de serviços `healthy`; o diagrama do
[README](README.md#arquitetura); o Qdrant dashboard com a coleção `mlops_docs` (251 pontos).

**Plano B:** aluno com ❌ no doctor → monitor de apoio. Serviço não `healthy` → `make ps` e
logs; se for o BGE-M3 ainda carregando, esperar.

## Etapa 01 — DVC + validação (8 min)

**Fala-chave:** "No git fica só um ponteiro com o hash; os dados vêm do remote. Trocar de v1
para v2 é trocar de ponteiro. E dado versionado ainda pode estar errado: antes de indexar,
os chunks passam por um contrato do Great Expectations, que por sua vez tem testes Pytest."

**Comandos:** os 5 passos de [01](docs/etapas/01-dados-dvc-validacao.md#comandos-na-mão):
`uv run dvc pull`, `cat data/corpus/raw/v1.dvc`, `uv run dvc status` +
`diff -rq data/corpus/raw/v1 data/corpus/raw/v2`,
`uv run python -m llmops_recap.validation.expectations` e
`uv run pytest tests/validation -v`.

**Na tela:** o ponteiro `.dvc` (é só isso que está no git); o `diff` v1 → v2 (vllm, feast,
`prefect/tasks.mdx` adicionados; `mcp/architecture.mdx` modificado) e "Resultado: APROVADO".

**Plano B:** `dvc pull` falhou e os dados já estão na máquina → siga do passo 2, que só usa
arquivos locais. Aluno perdido → `make etapa-01`.

**Checkpoint:** fim previsto 0:13.

## Etapa 02 — Feast (5 min)

**Fala-chave:** "Feature store é uma definição só para treino e produção: loja offline para
histórico, online para servir rápido. Aqui as features são de cada trecho da documentação:
tamanho, frescor e qualidade da fonte, e servem para reordenar o que o Qdrant devolveu."

**Comandos:** os 4 passos de [02](docs/etapas/02-feature-store-feast.md#comandos-na-mão):
`uv run python -m llmops_recap.features.store` (loja offline),
`uv run feast -c feature_repo apply`, `... materialize-incremental` e
`... get-online-features` de um chunk.

**Na tela:** a FeatureView `chunk_stats` no `feature-views list`; a mesma feature no parquet
offline e no online store. Se sobrar tempo, a visão guiada
(`uv run python scripts/etapa_02.py`) mostra o rerank: fontes de qualidade 0,9 sobem.

**Plano B:** erro de Feast → `make etapa-02` (atalho) ou só a explicação do rerank na tela do
condutor. O RAG funciona sem Feast (pula o rerank).

## Etapa 03 — Prefect (8 min)

**Fala-chave:** "Um pipeline é código Python com `@flow` e `@task`; o orquestrador registra
cada execução, guarda logs e mostra onde falhou. Se a validação falha, nada é indexado. O
treino termina registrando o modelo no MLflow."

**Comandos:** os 3 passos de [03](docs/etapas/03-pipelines-prefect.md#comandos-na-mão):
`export PREFECT_API_URL=http://localhost:4200/api`, depois
`uv run python -m llmops_recap.pipelines.flows index --version v1` e `... flows train`.
Sem o `export`, os runs não aparecem na UI do Prefect (erro mais provável da etapa).

**Na tela:** Prefect (http://localhost:4200) → o run `indexacao-v1` e o grafo das tasks; o
run do treino; no MLflow, o experimento `topic-classifier` com o run novo.

**Plano B:** Prefect fora → reiniciar o `prefect` (como o `mlflow` no
[B4](#b4-mlflow-fora), trocando o nome do serviço) e mostrar a UI do condutor.
Aluno perdido → `make etapa-03` (já exporta o `PREFECT_API_URL`).

**Checkpoint:** fim previsto 0:26. Ao terminar, **já dispare** a avaliação da v1 (passo 2 da
etapa 04, no mesmo terminal) e faça a fala da 04 enquanto roda.

## Etapa 04 — Tracking + avaliação (8 min)

**Fala-chave:** "Avaliar RAG é avaliar o retrieval (hit@k: o trecho certo veio?) e a
geração (um LLM juiz dá nota de fidelidade e relevância). A v1 e a v2 diferem só pelo
prompt. O baseline mostra o trade-off: a v2 recusa 100% das perguntas fora do corpus e a v1
nenhuma, mas a v2 perde relevância quando a resposta exige juntar duas docs."

**Comandos:** [04](docs/etapas/04-tracking-avaliacao-mlflow.md#comandos-na-mão):
`uv run python -m llmops_recap.pipelines.flows evaluate --variant v1` e depois `--variant v2`
(~190 chamadas ao LLM no total; alguns minutos), no terminal que já tem o `PREFECT_API_URL`.
A página traz os dois caminhos: com GPU (padrão), `LLM_PROVIDER=vllm` na frente do comando,
e respostas e juiz saem do Qwen local; sem GPU, `LLM_PROVIDER=openai` (ou `gemini`). Diga em
voz alta qual LLM está julgando: o juiz é sempre o mesmo provider das respostas.

**Na tela:** MLflow → `rag-eval` → selecionar `eval-v1` e `eval-v2` → **Compare**:
`prompt_sha` diferente, `refusal_accuracy` 0 × 1, `relevance` 5,0 × 4,72 (valores do
baseline, gerado com `gpt-4.1-mini`; com o Qwen os da hora podem variar mais, e o param
`provider` mostra quem respondeu).

**Plano B:** demorando → mostrar o Compare pré-rodado na máquina do condutor e seguir; o
aluno deixa o comando terminando. API caiu → plano B do provider (o comando lê o `.env`
na hora). Sem chave: a avaliação roda só hit@k (`judge_skipped`). Aluno perdido →
`make etapa-04`.

**Checkpoint:** fim previsto 0:34.

## Etapa 05 — Registry (4 min)

**Fala-chave:** "O registry guarda os modelos que importam, com aliases. O RAG carrega
`@champion` e não sabe que versão é. O alias só anda se o novo modelo for pelo menos tão bom
quanto o atual. E o prompt também é versionado: aliases `rag-v1` e `rag-v2`."

**Comandos:** [05](docs/etapas/05-model-registry.md#comandos-na-mão): o `curl` na API
REST do MLflow que resolve `topic-classifier@champion` (passo 1) e, para a visão completa,
`uv run python scripts/etapa_05.py` (passo 4). Os passos 2 e 3 (modelo inteiro e alias do
prompt) só se sobrar tempo.

**Na tela:** o JSON do alias com `version` e `run_id`; a tabela de versões com o `champion` na mais recente; os templates dos prompts
(as regras de recusa e citação do v2); MLflow → Models e Prompts.

**Plano B:** "Nenhuma versão registrada" (ou `RESOURCE_DOES_NOT_EXIST` no `curl`) → a
etapa 03 não terminou; mostrar a tela do condutor. Aluno perdido → `make etapa-05`.

**Checkpoint:** fim previsto 0:38. **Se passou de 0:40, pule o passo 3 da etapa 08 (blue-green e shadow).**

## Etapa 06 — SHAP e fairness (5 min)

**Fala-chave:** "SHAP mostra quanto cada palavra empurrou a decisão. 'Qual a diferença entre
um Deployment e um StatefulSet?' é Kubernetes, mas o modelo diz deploy-strategies, por
causa da palavra 'deployment'. E a acurácia de 0,86 esconde um gap de 0,40 entre o melhor
tópico e o pior."

**Comando:** [06](docs/etapas/06-explicabilidade-fairness-shap.md#comandos-na-mão):
`uv run python -m llmops_recap.classifier.train --shap-png reports/shap_summary.png` e abrir
o PNG.

**Na tela:** acurácia por tópico (dvc 1,0 … cicd 0,6), `fairness_gap = 0.400`, as duas
explicações SHAP e `reports/shap_summary.png`. Feche com a pergunta: o treino é só em
português e mais da metade do golden set (29 de 48) é em inglês; o filtro por tópico (proba ≥ 0,6) quase nunca
entra. Bug, proteção ou problema de fairness?

**Plano B:** roda localmente, sem serviços. Se falhar, mostrar a tela do condutor
(atalho: `make etapa-06`).

## Etapa 07 — vLLM (5 min)

**Fala-chave:** "Servir um LLM de 7B é gerenciar memória de GPU: pesos quantizados e KV
cache. O vLLM faz isso com PagedAttention e continuous batching, e expõe a mesma API da
OpenAI, inclusive tool calling. Trocar para o modelo local é mudar uma variável."

**Comandos:** [07](docs/etapas/07-serving-vllm.md#comandos-na-mão), só na 4090:
`nvidia-smi`, `curl -s http://localhost:8001/v1/models`, o `curl` de chat completion e
`uv run python scripts/etapa_07.py` (tool calling). Os alunos sem GPU assistem e, se
quiserem, rodam a alternativa da página: o mesmo `curl` de chat completion na API da OpenAI
ou do Gemini, para ver o formato idêntico.

**Na tela:** `nvidia-smi` com ~60% da VRAM; `/v1/models` com o Qwen; a resposta do `curl`
com o bloco `usage`; o modelo pedindo `set_gateway_config` com `canary_weight` 30. Avise:
"na etapa 11 isso vira tool MCP".

**Plano B:** vLLM não respondeu → `make ps` e o log do `vllm` ([B1](#b1-vllm-ou-provider-falhou);
o `vllm` precisa estar `healthy`, e o primeiro start baixa ~5,5 GB). Se não der, mostrar o `compose.gpu.yaml` e explicar as flags.
Apertado de tempo → pule o `curl` de chat (passo 3) e vá direto ao tool calling.

**Checkpoint:** fim previsto 0:48. Se passou de 0:52, etapa 09 com `--n 20` nos envios de tráfego.

## Etapa 08 — Deploy (8 min)

**Fala-chave:** "O gateway fica na frente das duas versões e muda a estratégia em tempo real.
Canary: uma fração do tráfego para a v2. Blue-green: tudo de um lado, troca instantânea.
Shadow: a v2 recebe uma cópia e o usuário nunca vê a resposta dela."

**Comandos:** os 5 passos de [08](docs/etapas/08-estrategias-deploy-gateway.md#comandos-na-mão),
todos `curl` no gateway: `GET /admin/config`; `PUT` com `canary_weight` 50 e o laço de 10
perguntas contando o `X-Variant`; `PUT` blue-green e shadow + `tail` do
`runtime/logs/requests.jsonl`; `PUT` com `canary_weight` 150 (→ 422); `PUT` restaurando
`canary`/10/`v1`. ~12 chamadas ao LLM.

**Na tela:** a contagem de `x-variant` (perto de 5 × 5, nunca exata); as duas linhas do log
com `is_shadow` false/true; o `HTTP 422`. Se quiser, repita o 422 no Swagger
(http://localhost:8000/docs).

**Plano B:** gateway inacessível → `make ps` e logs do `rag-v1`/`rag-v2`. Atrasado → pule o
passo 3, mas **sempre** rode o passo 5 (restaurar). Aluno perdido → `make etapa-08` (a visão
guiada restaura a configuração no fim, mesmo com Ctrl+C).

**Checkpoint:** fim previsto 0:56.

## Etapa 09 — Drift (6 min)

**Fala-chave:** "Modelo em produção piora em silêncio. Sem rótulo, a gente vigia sinais: o
tópico das perguntas e a similaridade do melhor trecho. Mandamos perguntas sobre
ferramentas que não estão no corpus, e o Evidently acusa drift em `topic` e `top_score`."

**Comandos:** [09](docs/etapas/09-monitoramento-drift-evidently.md#comandos-na-mão):
`uv run python -m llmops_recap.monitoring.traffic` duas vezes (`--tag reference` com
`data/traffic/reference_questions.jsonl`, `--tag current` com
`data/traffic/drift_questions.jsonl`), `tail -n 1` do log e
`uv run python -m llmops_recap.monitoring.drift --out reports/drift.html`. 80 chamadas;
atrasado: `--n 20` nos dois envios.

**Na tela:** "DRIFT DETECTADO" e as colunas; `reports/drift.html` no navegador, na coluna
`top_score`. Avise: o teste de `topic` é sensível; até duas amostras do mesmo tráfego podem
acusar drift. Drift é alarme, não veredito.

**Plano B:** "Dados insuficientes" → requisições falharam (veja a etapa 08 / provider). Mostrar
o relatório da máquina do condutor. Aluno perdido → `make etapa-09` (ou
`TRAFFIC_N=20 make etapa-09`).

**Checkpoint:** fim previsto 1:02.

## Etapa 10 — CI/CD (6 min)

**Fala-chave:** "Em ML, o CI pergunta se o modelo ainda é bom. Todo PR roda testes e uma
avaliação, e o CML comenta a tabela de métricas contra o baseline no próprio PR. Abra o PR
contra a main do seu fork: de fork para o repo original, o token não pode comentar."

**Comandos:** [10](docs/etapas/10-cicd-github-actions-cml.md#comandos-na-mão):
o `scripts/cml_report.py` com o baseline e os dois `reports/metrics_v*.json` (passo 1,
sem serviços, sem rede); os
comandos `git`/`gh` do PR (passos 2 e 3) o condutor **mostra** no PR já preparado, sem
esperar o CI.

**Na tela:** a tabela do passo 1; depois, no GitHub, o PR preparado com os dois jobs e o
comentário do CML. Mencione: sem secret, só hit@k e "Judge pulado".

**Plano B:** sem `reports/metrics_v*.json` → usar a tela do condutor (a etapa 04 já rodou
lá). Aluno perdido → `make etapa-10`.

**Checkpoint:** fim previsto 1:08.

## Etapa 11 — MCP + Open WebUI (8 min)

**Fala-chave:** "MCP padroniza como um app oferece ferramentas a um LLM. Nosso servidor
expõe 6 tools que amarram a aula: RAG, busca, MLflow e o gateway. No chat, o modelo decide
chamar as tools, e a validação do gateway continua valendo."

**Comandos:** [11](docs/etapas/11-mcp-open-webui.md#comandos-na-mão):
`uv run python scripts/etapa_11.py` (as tools pelo cliente MCP), os dois `curl` no gateway
(`/v1/models` e `/v1/chat/completions` com `mlops-rag`), o Open WebUI
(http://localhost:3000) e, no fim, `curl -s localhost:8000/admin/config`.

**Na tela:** a lista das 6 tools; a resposta do `mlops-rag` em formato OpenAI; no Open WebUI, um modelo **do provider** (não o
`mlops-rag`: na 4090, `Qwen/Qwen2.5-7B-Instruct-AWQ`; sem GPU, `gpt-4.1-mini` ou
`gemini-2.5-flash`), o servidor "LLMOps Recap" ativado, Function Calling em **Native**, o prompt
"Coloque 50% de canary e me diga qual a versão champion do classificador"; depois
`curl localhost:8000/admin/config` e o pedido de "150% de canary" falhando.

**Plano B:** as tools não aparecem → conferir que o serviço `mcp` está `healthy` (`make ps`)
e recarregar a página; o modelo responde sem chamar tool → ativar "Function Calling: Native"
ou trocar de modelo (o ensaio diz qual funcionou melhor). Sem chave: rodar só o passo 1
(sem LLM) e assistir o chat na tela do condutor. Aluno perdido → `make etapa-11`.

**Fechamento (30 s):** apontar o [bônus de Kubernetes](docs/etapas/bonus-kubernetes.md) para
casa e lembrar que cada etapa tem a sua página em [docs/etapas](docs/etapas/).

---

## Checklist de ensaio

Fazer duas vezes: na máquina com RTX 4090 (`make up-gpu`) e num notebook sem GPU
(`make up`), com o `.env` de um aluno típico. Cronometrar cada etapa e anotar.

| Etapa | Tempo 4090 | Tempo notebook | Saída confere com a doc? | Observações |
|---|---|---|---|---|
| setup (`make setup`) | | | | |
| `make up` / `make up-gpu` (primeiro start) | | | | |
| 00 | | | | |
| 01 | | | | |
| 02 | | | | |
| 03 | | | | |
| 04 | | | | |
| 05 | | | | |
| 06 | | | | |
| 07 | | — | | |
| 08 | | | | |
| 09 | | | | |
| 10 | | | | |
| 11 (script + Open WebUI) | | | | |

Conferir durante o ensaio:

- [ ] Total abaixo de 76 min (sem contar o `make up-gpu`/`make up`), **colando os comandos das páginas**,
      não com `make etapa-NN`. Se passar, cortar comandos (checkpoints acima), não minutos.
- [ ] Todo comando das seções "Comandos (na mão)" roda como está escrito, numa máquina
      Linux limpa (inclusive o laço de `curl` da 08 e o `date -u` do Feast na 02).
- [ ] Etapa 04: tempo real das ~190 chamadas com o Qwen no vLLM (padrão) e com
      `gpt-4.1-mini` e `gemini-2.5-flash` (o nível gratuito do Gemini tem limite por minuto:
      ver se a avaliação aguenta); anotar quanto as notas do Qwen se afastam do baseline.
- [ ] Etapa 07: o Qwen realmente responde com tool call (`set_gateway_config`) e não texto.
- [ ] Etapa 09: as colunas com drift são `topic` e `top_score`, com 40 e com 20 perguntas.
- [ ] Etapa 11: as tools aparecem como `llmops_*` no Open WebUI; o prompt de 50% de canary
      chama as duas tools com o Qwen do vLLM (padrão), com `gpt-4.1-mini` e com
      `gemini-2.5-flash`; anotar se "Function Calling: Native" é necessário.
- [ ] Plano B do provider ([B1](#b1-vllm-ou-provider-falhou)): trocar `LLM_PROVIDER` de
      `vllm` para `openai`/`gemini` e de volta, recriando `rag-v1`/`rag-v2`; medir quanto
      tempo leva com GPU e em CPU.
- [ ] O passo 5 da etapa 08 restaura a configuração do gateway; Ctrl+C no meio da visão
      guiada (`make etapa-08`) também.
- [ ] `make doctor` na 4090 com o `.env` padrão (`vllm`, sem chave) antes e depois do
      `make up-gpu`, e num notebook sem GPU com o `.env` padrão (tem que acusar ❌ e mandar
      trocar para `openai`/`gemini`) e com a chave errada: mensagens claras.
- [ ] Atualizar este roteiro e as páginas das etapas com o que mudou.
