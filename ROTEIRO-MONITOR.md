# Roteiro do monitor

Guia de quem conduz a aula (1h20, tour guiado, sem slides) e dos monitores de apoio. Os
alunos acompanham pelo [README](README.md) e pelas páginas de [docs/etapas](docs/etapas/).
A ideia é o formato "teoria junto da prática": rode o comando, e explique o conceito
**enquanto** a saída aparece, apontando para a tela.

## Papéis

- **Monitor condutor:** compartilha a tela (máquina com RTX 4090, stack com `make up-gpu`),
  roda cada `make etapa-NN` e faz as falas. Não resolve problema individual ao vivo.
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

Folga: ~4 min. As etapas que chamam o LLM muitas vezes são as que estouram: **04** (~190
chamadas), **08** (~56) e **09** (80). Os tempos de execução reais ainda precisam ser
medidos no ensaio (checklist no fim).

## Checkpoints de tempo

| Ao terminar | Previsto | Se passou de | Corte |
|---|---:|---:|---|
| Etapa 01 | 0:13 | 0:16 | Na 02, mostre só a seção 4 (rerank) e pule a leitura da tabela de qualidade. |
| Etapa 03 | 0:26 | 0:30 | Na 04, não espere a avaliação: mostre o Compare do MLflow pré-rodado na sua máquina e siga para a 05 enquanto os alunos terminam. |
| Etapa 05 | 0:38 | 0:40 | Na 08, **pule a demo de shadow**: dê Ctrl+C depois da seção 4 (o script espera as perguntas em andamento e restaura a configuração original no `finally`) e explique o shadow pelo código de `src/llmops_recap/gateway/routing.py`. |
| Etapa 07 | 0:48 | 0:52 | Na 09, rode `TRAFFIC_N=20 make etapa-09` (40 chamadas em vez de 80). |
| Etapa 09 | 1:02 | 1:06 | Na 10, mostre só a seção 2 (a tabela) e o PR já aberto no GitHub; pule a seção 3. |
| Etapa 10 | 1:08 | 1:12 | Na 11, pule as seções 1–3 do script e vá direto ao Open WebUI (passos 4 a 7). |

Se tudo atrasar muito: a etapa 11 **não se corta**. É o fechamento que amarra a aula.
Corte de 06 e 07 antes (as duas cabem em 2 minutos de fala cada, olhando a saída na tela).

## Antes da aula

**Uma semana antes (grupo de monitores)**

- [ ] Se algum dado versionado mudou, republicar o store do DVC
      (`scripts/publish_dvc_store.sh`, ver "Para mantenedores" no [README](README.md)) e
      conferir `uv run dvc pull -r public` num clone limpo.
- [ ] Fazer o ensaio completo (checklist abaixo) numa máquina com 4090 e num notebook sem GPU.
- [ ] Mandar para a turma: "clone o repo, `cp .env.example .env`, preencha a chave,
      `make setup` e `make doctor`; traga o doctor verde".
- [ ] Preparar no GitHub um fork com um PR já aberto mudando o prompt v2, com o comentário
      do CML visível (para a etapa 10).

**No dia, 30 minutos antes**

- [ ] Máquina do condutor: `make up-gpu`, `make etapa-00` verde, vLLM `healthy` em `make ps`.
- [ ] Rodar `make etapa-04` uma vez na máquina do condutor (deixa o Compare do MLflow pronto
      para o plano B).
- [ ] Abas abertas: MLflow (5000), Prefect (4200), Qdrant (6333/dashboard), gateway
      (8000/docs), Open WebUI (3000), o PR do fork no GitHub.
- [ ] Alunos: `make up` (ou `make up-gpu`) e `make etapa-00`. O primeiro start em CPU pode
      levar alguns minutos parado em "Waiting" (BGE-M3 carregando): é normal.
- [ ] Ter uma segunda chave (Gemini) à mão para o plano B do provider.

## Plano B geral

| Problema | O que fazer |
|---|---|
| API caiu, chave inválida, sem cota (RAG responde 503 nomeando o provider) | Trocar o provider no `.env` (`LLM_PROVIDER=gemini` e `GEMINI_API_KEY`) e recriar só o RAG: `docker compose up -d rag-v1 rag-v2` (com GPU, `docker compose -f compose.yaml -f compose.gpu.yaml up -d rag-v1 rag-v2`). Em CPU leva alguns minutos (BGE-M3): o aluno assiste a tela enquanto isso. Scripts no host (etapa 04) leem o `.env` na hora. |
| Sem GPU | `make up` + provider de nuvem. Etapa 07: assistir. |
| Serviço não sobe | `make ps` para ver qual; `docker compose logs <serviço>` para o motivo. Porta ocupada: `make doctor` mostra qual. Último recurso: `make reset && make up` (apaga volumes, refaz o bootstrap). |
| Gateway inacessível nas etapas 08/09 | `make ps`: gateway depende de `rag-v1` e `rag-v2` saudáveis. Se um RAG caiu, `docker compose logs rag-v1`. |
| MLflow fora (etapas 03–05) | `docker compose restart mlflow`; o RAG continua respondendo com o prompt local enquanto isso. |
| Aluno sem chave nenhuma | Acompanha pela tela do condutor; as etapas 01, 02, 03, 05, 06, 10 e 11 (seções 1–3) rodam sem LLM. |

---

## Etapa 00 — Visão geral (5 min)

**Fala-chave:** "Hoje a gente não escreve código: vamos operar um sistema inteiro, um
assistente que responde perguntas sobre a documentação das ferramentas que estudamos. Cada
etapa liga uma peça desse sistema a um tema do grupo. E o LLM é trocável: OpenAI, Gemini
ou um modelo local, mudando uma variável."

**Comando:** `make etapa-00`

**Na tela:** o doctor verde; a tabela de serviços `healthy`; o diagrama do
[README](README.md#arquitetura); o Qdrant dashboard com a coleção `mlops_docs` (251 pontos).

**Plano B:** aluno com ❌ no doctor → monitor de apoio. Serviço não `healthy` → `make ps` e
logs; se for o BGE-M3 ainda carregando, esperar.

## Etapa 01 — DVC + validação (8 min)

**Fala-chave:** "No git fica só um ponteiro com o hash; os dados vêm do remote. Trocar de v1
para v2 é trocar de ponteiro. E dado versionado ainda pode estar errado: antes de indexar,
os chunks passam por um contrato do Great Expectations, que por sua vez tem testes Pytest."

**Comando:** `make etapa-01`

**Na tela:** abra `data/corpus/raw/v1.dvc` no editor; na saída, o diff v1 → v2 (vllm, feast,
`prefect/tasks.mdx` adicionados; `mcp/architecture.mdx` modificado) e "Resultado: APROVADO".

**Plano B:** `dvc pull` falhou e os dados já estão na máquina →
`uv run pytest tests/validation -v && uv run python scripts/etapa_01.py`.

**Checkpoint:** fim previsto 0:13.

## Etapa 02 — Feast (5 min)

**Fala-chave:** "Feature store é uma definição só para treino e produção: loja offline para
histórico, online para servir rápido. Aqui as features são de cada trecho da documentação:
tamanho, frescor e qualidade da fonte, e servem para reordenar o que o Qdrant devolveu."

**Comando:** `make etapa-02`

**Na tela:** a FeatureView `chunk_stats`; a seção 4, com a ordem antes e depois do rerank
(fontes de qualidade 0,9 sobem).

**Plano B:** erro de Feast → seguir só com a explicação da seção 4 na tela do condutor. O RAG
funciona sem Feast (pula o rerank).

## Etapa 03 — Prefect (8 min)

**Fala-chave:** "Um pipeline é código Python com `@flow` e `@task`; o orquestrador registra
cada execução, guarda logs e mostra onde falhou. Se a validação falha, nada é indexado. O
treino termina registrando o modelo no MLflow."

**Comando:** `make etapa-03`

**Na tela:** Prefect (http://localhost:4200) → o run `indexacao-v1` e o grafo das tasks; o
run do treino; no MLflow, o experimento `topic-classifier` com o run novo.

**Plano B:** Prefect fora → `docker compose restart prefect` e mostrar a UI do condutor.

**Checkpoint:** fim previsto 0:26. Ao terminar, **já dispare** `make etapa-04` e faça a fala
da 04 enquanto roda.

## Etapa 04 — Tracking + avaliação (8 min)

**Fala-chave:** "Avaliar RAG é avaliar o retrieval (hit@k: o trecho certo veio?) e a
geração (um LLM juiz dá nota de fidelidade e relevância). A v1 e a v2 diferem só pelo
prompt. O baseline mostra o trade-off: a v2 recusa 100% das perguntas fora do corpus e a v1
nenhuma, mas a v2 perde relevância quando a resposta exige juntar duas docs."

**Comando:** `make etapa-04` (~190 chamadas ao LLM; alguns minutos)

**Na tela:** MLflow → `rag-eval` → selecionar `eval-v1` e `eval-v2` → **Compare**:
`prompt_sha` diferente, `refusal_accuracy` 0 × 1, `relevance` 5,0 × 4,72 (valores do
baseline; os da hora podem variar um pouco).

**Plano B:** demorando → mostrar o Compare pré-rodado na máquina do condutor e seguir; o
aluno deixa o comando terminando. API caiu → plano B do provider (o script lê o `.env` na
hora). Sem chave: a avaliação roda só hit@k (`judge_skipped`).

**Checkpoint:** fim previsto 0:34.

## Etapa 05 — Registry (4 min)

**Fala-chave:** "O registry guarda os modelos que importam, com aliases. O RAG carrega
`@champion` e não sabe que versão é. O alias só anda se o novo modelo for pelo menos tão bom
quanto o atual. E o prompt também é versionado: aliases `rag-v1` e `rag-v2`."

**Comando:** `make etapa-05`

**Na tela:** a tabela de versões com o `champion` na mais recente; os templates dos prompts
(as regras de recusa e citação do v2); MLflow → Models e Prompts.

**Plano B:** "Nenhuma versão registrada" → a etapa 03 não terminou; mostrar a tela do
condutor.

**Checkpoint:** fim previsto 0:38. **Se passou de 0:40, pule a demo de shadow na etapa 08.**

## Etapa 06 — SHAP e fairness (5 min)

**Fala-chave:** "SHAP mostra quanto cada palavra empurrou a decisão. 'Qual a diferença entre
um Deployment e um StatefulSet?' é Kubernetes, mas o modelo diz deploy-strategies, por
causa da palavra 'deployment'. E a acurácia de 0,86 esconde um gap de 0,40 entre o melhor
tópico e o pior."

**Comando:** `make etapa-06`

**Na tela:** acurácia por tópico (dvc 1,0 … cicd 0,6), `fairness_gap = 0.400`, as duas
explicações SHAP e `reports/shap_summary.png`. Feche com a pergunta: o treino é só em
português e mais da metade do golden set (29 de 48) é em inglês; o filtro por tópico (proba ≥ 0,6) quase nunca
entra. Bug, proteção ou problema de fairness?

**Plano B:** roda localmente, sem serviços. Se falhar, mostrar a tela do condutor.

## Etapa 07 — vLLM (5 min)

**Fala-chave:** "Servir um LLM de 7B é gerenciar memória de GPU: pesos quantizados e KV
cache. O vLLM faz isso com PagedAttention e continuous batching, e expõe a mesma API da
OpenAI, inclusive tool calling. Trocar para o modelo local é mudar uma variável."

**Comando:** `make etapa-07` (só na 4090; sem GPU, o script avisa e sai)

**Na tela:** `nvidia-smi` com ~60% da VRAM; `/v1/models` com o Qwen; o modelo pedindo
`set_gateway_config` com `canary_weight` 30. Avise: "na etapa 11 isso vira tool MCP".

**Plano B:** vLLM não respondeu → `make ps` (o `vllm` precisa estar `healthy`; o primeiro
start baixa ~5,5 GB). Se não der, mostrar o `compose.gpu.yaml` e explicar as flags.

**Checkpoint:** fim previsto 0:48. Se passou de 0:52, etapa 09 com `TRAFFIC_N=20`.

## Etapa 08 — Deploy (8 min)

**Fala-chave:** "O gateway fica na frente das duas versões e muda a estratégia em tempo real.
Canary: uma fração do tráfego para a v2. Blue-green: tudo de um lado, troca instantânea.
Shadow: a v2 recebe uma cópia e o usuário nunca vê a resposta dela."

**Comando:** `make etapa-08` (~56 chamadas ao LLM)

**Na tela:** os histogramas de `X-Variant` (10% e 50%); a troca do blue-green; as linhas de
shadow no log. No Swagger (http://localhost:8000/docs), um `PUT /admin/config` com
`{"canary_weight": 150}` → 422.

**Plano B:** gateway inacessível → `make ps` e logs do `rag-v1`/`rag-v2`. Atrasado → Ctrl+C
depois da seção 4 (a configuração é restaurada).

**Checkpoint:** fim previsto 0:56.

## Etapa 09 — Drift (6 min)

**Fala-chave:** "Modelo em produção piora em silêncio. Sem rótulo, a gente vigia sinais: o
tópico das perguntas e a similaridade do melhor trecho. Mandamos perguntas sobre
ferramentas que não estão no corpus, e o Evidently acusa drift em `topic` e `top_score`."

**Comando:** `make etapa-09` (80 chamadas; atrasado: `TRAFFIC_N=20 make etapa-09`)

**Na tela:** "DRIFT DETECTADO" e as colunas; `reports/drift.html` no navegador, na coluna
`top_score`. Avise: o teste de `topic` é sensível; até duas amostras do mesmo tráfego podem
acusar drift. Drift é alarme, não veredito.

**Plano B:** "Dados insuficientes" → requisições falharam (veja a etapa 08 / provider). Mostrar
o relatório da máquina do condutor.

**Checkpoint:** fim previsto 1:02.

## Etapa 10 — CI/CD (6 min)

**Fala-chave:** "Em ML, o CI pergunta se o modelo ainda é bom. Todo PR roda testes e uma
avaliação, e o CML comenta a tabela de métricas contra o baseline no próprio PR. Abra o PR
contra a main do seu fork: de fork para o repo original, o token não pode comentar."

**Comando:** `make etapa-10` (sem serviços, sem rede)

**Na tela:** a tabela da seção 2; depois, no GitHub, o PR preparado com os dois jobs e o
comentário do CML. Mencione: sem secret, só hit@k e "Judge pulado".

**Plano B:** sem `reports/metrics_v*.json` → usar a tela do condutor (a etapa 04 já rodou lá).

**Checkpoint:** fim previsto 1:08.

## Etapa 11 — MCP + Open WebUI (8 min)

**Fala-chave:** "MCP padroniza como um app oferece ferramentas a um LLM. Nosso servidor
expõe 6 tools que amarram a aula: RAG, busca, MLflow e o gateway. No chat, o modelo decide
chamar as tools, e a validação do gateway continua valendo."

**Comando:** `make etapa-11`, depois Open WebUI (http://localhost:3000)

**Na tela:** a lista das 6 tools; no Open WebUI, um modelo **do provider** (não o
`mlops-rag`), o servidor "LLMOps Recap" ativado, Function Calling em **Native**, o prompt
"Coloque 50% de canary e me diga qual a versão champion do classificador"; depois
`curl localhost:8000/admin/config` e o pedido de "150% de canary" falhando.

**Plano B:** as tools não aparecem → conferir que o serviço `mcp` está `healthy` (`make ps`)
e recarregar a página; o modelo responde sem chamar tool → ativar "Function Calling: Native"
ou trocar de modelo (o ensaio diz qual funcionou melhor). Sem chave: rodar só
`make etapa-11` (seções 1–3, sem LLM) e assistir o chat na tela do condutor.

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

- [ ] Total abaixo de 76 min (sem contar o `make up`). Se passar, ajustar os checkpoints
      acima.
- [ ] Etapa 04: tempo real das ~190 chamadas com `gpt-4.1-mini` e com `gemini-2.5-flash`
      (o nível gratuito do Gemini tem limite por minuto: ver se a avaliação aguenta).
- [ ] Etapa 07: o Qwen realmente responde com tool call (`set_gateway_config`) e não texto.
- [ ] Etapa 09: as colunas com drift são `topic` e `top_score`, com 40 e com 20 perguntas.
- [ ] Etapa 11: as tools aparecem como `llmops_*` no Open WebUI; o prompt de 50% de canary
      chama as duas tools com `gpt-4.1-mini` e com `gemini-2.5-flash`; anotar se
      "Function Calling: Native" é necessário.
- [ ] Plano B do provider: trocar `LLM_PROVIDER` e recriar `rag-v1`/`rag-v2`; medir quanto
      tempo leva em CPU.
- [ ] Ctrl+C no meio da etapa 08 restaura a configuração do gateway.
- [ ] `make doctor` num notebook sem GPU e com a chave errada: mensagens claras.
- [ ] Atualizar este roteiro e as páginas das etapas com o que mudou.
