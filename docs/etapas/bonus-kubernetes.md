# Bônus (para casa) — RAG v1/v2 no Kubernetes com canary no ingress

[← Etapa 11](11-mcp-open-webui.md) · [Índice](../../README.md#etapas-da-aula)

## Tema(s) do grupo

Kubernetes (kind) · Estratégias de deploy (canary na borda do cluster).

## Conceito em 3 parágrafos

Na etapa 08 o canary foi feito por um gateway escrito por nós. Em produção, essa decisão
costuma ficar na **infraestrutura**: o controlador de ingress (ou um service mesh, ou a
Gateway API) divide o tráfego entre duas versões, e a aplicação nem sabe que existe um
canary. Este bônus refaz o mesmo experimento num cluster Kubernetes local com **kind**
(Kubernetes dentro de containers Docker, sem sudo).

No cluster, cada variante é um **Deployment** com seu **Service** (`rag-v1`, `rag-v2`),
ambos lendo o mesmo **Qdrant**, que um **Job** (`index-v1`) popula com os embeddings
pré-calculados. Na borda, o **ingress-nginx** tem dois Ingress para o mesmo host e
caminho: o principal aponta para a v1, e o segundo, marcado como canary, desvia
`canary-weight`% do tráfego para a v2. Mudar o peso é anotar o Ingress, sem redeploy.

O cluster é deliberadamente menor que a stack do Compose: o MLflow fica fora, então o RAG
degrada como projetado (sem filtro de tópico, com o prompt local de `rag.prompts`, sem
rerank do Feast). É uma boa demonstração da arquitetura "degrada em vez de quebrar": cada
dependência opcional que falta tira uma melhoria, não derruba o serviço.

## Comando

Requer `kind` v0.33.0, `kubectl` e o `make setup` já rodado (imagem do app, índice do DVC
e BGE-M3 no cache).

**O LLM aqui é sempre externo.** O cluster kind roda só em CPU e não tem o vLLM: o padrão da
aula (`LLM_PROVIDER=vllm`, RTX 4090) não vale neste bônus, nem numa máquina com GPU. O
`make k8s-up` copia o `.env` para o Secret `llm-keys`, então, antes dele, deixe no `.env` o
provider de nuvem e a chave (sem aspas). Com OpenAI:

```dotenv
LLM_PROVIDER=openai
OPENAI_API_KEY=sua-chave-openai
```

Ou com Gemini:

```dotenv
LLM_PROVIDER=gemini
GEMINI_API_KEY=sua-chave-gemini
```

Se o `.env` ficar com `LLM_PROVIDER=vllm`, os pods sobem, mas cada pergunta responde HTTP
503 (o vLLM não é acessível de dentro do cluster).

```bash
make k8s-up                # cluster, ingress-nginx, Qdrant, Job de indexação, rag-v1 e rag-v2
make k8s-canary WEIGHT=30  # 30% para a v2 (kubectl annotate --overwrite)
make k8s-demo              # 50 perguntas em http://localhost:8080/ask (50 chamadas ao LLM)
make k8s-down              # apaga o cluster
```

## O que observar

- O `make k8s-up` esperando os rollouts: o primeiro start carrega o BGE-M3 em CPU em cada
  pod (a `startupProbe` tolera até ~10 min).
- Os pods `qdrant`, `rag-v1`, `rag-v2`, o Job `index-v1` completo e os Ingress `rag` e
  `rag-canary`:

  ```bash
  kubectl --context kind-llmops-recap -n llmops-recap get pods,svc,ingress
  ```
- O `make k8s-demo` com `WEIGHT=30`: cerca de 30% das respostas com `variant` v2 (a demo
  conta o campo `variant` do JSON, porque sem o gateway ninguém põe o header `X-Variant`).
- Mude o peso para 0 (rollback) e para 100 (promoção) e rode a demo de novo, sem
  redeploy:

  ```bash
  make k8s-canary WEIGHT=0 && make k8s-demo
  make k8s-canary WEIGHT=100 && make k8s-demo
  ```

## Onde está no código

- `k8s/README.md`: decisões, versões e limitações em detalhe.
- `k8s/kind-config.yaml`: template do cluster (porta 80 do nó em 127.0.0.1:8080 e os
  `extraMounts` do repo e do cache do HF).
- `k8s/rag-v1.yaml` e `k8s/rag-v2.yaml`: Deployments, Services e probes.
- `k8s/ingress-canary.yaml`: o Ingress principal e o canary.
- `k8s/qdrant.yaml`, `k8s/index-v1.yaml`, `k8s/namespace.yaml`, `k8s/secret.example.yaml`.
- `Makefile`: alvos `k8s-up`, `k8s-canary`, `k8s-demo` e `k8s-down`.
- `scripts/k8s_demo.py` e `tests/test_k8s_manifests.py`.

## Pergunta para pensar

O canary do ingress decide pela fração de requisições, igual ao nosso gateway, mas não
tem shadow nem a validação de configuração que escrevemos. O que você ganha e o que perde
movendo a estratégia de deploy do código da aplicação para a infraestrutura?

## Para ir além

- O projeto ingress-nginx foi aposentado em 2026: refaça o canary com a **Gateway API**
  (`HTTPRoute` com `backendRefs` ponderados).
- Ponha o MLflow no cluster e veja o filtro de tópico e o prompt do Registry voltarem.
- Troque o `make k8s-canary` por um rollout progressivo com Argo Rollouts (a doc de canary
  dele está no corpus: `data/corpus/raw/v1/argo-rollouts/canary.md`).
