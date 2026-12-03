# Bônus: RAG v1/v2 no Kubernetes (kind) com canary no ingress-nginx

O mesmo canary da etapa 08, agora feito pela borda do cluster: um Ingress principal manda
o tráfego para o `rag-v1` e um Ingress canary (mesmo host e caminho) desvia
`canary-weight`% dele para o `rag-v2`.

```
localhost:8080 ─▶ nó kind :80 ─▶ ingress-nginx ─┬─▶ Service rag-v1 ─▶ Pod rag-v1 ─┐
                                                └─▶ Service rag-v2 ─▶ Pod rag-v2 ─┴─▶ Qdrant
                                                    (canary-weight %)              (Job index-v1)
```

## Pré-requisitos

- Docker sem sudo, [`kind` v0.33.0](https://kind.sigs.k8s.io/) e `kubectl` no PATH.
- `make setup` já rodado: imagem `llmops-recap-app:0.1.0`, `data/index/embeddings.parquet`
  (DVC) e o BGE-M3 no cache do Hugging Face do host.
- `.env` com um provider de nuvem e a chave (`LLM_PROVIDER=openai` ou `gemini`): o cluster
  não tem vLLM, então o padrão da aula (`LLM_PROVIDER=vllm`) aqui responde 503.
- Memória: cada pod do RAG carrega o BGE-M3 em CPU (pede 2 GiB, limite 4 GiB).

## Comandos

```bash
make k8s-up                # cria o cluster, instala o ingress-nginx, indexa e sobe v1/v2
make k8s-canary WEIGHT=30  # 30% do tráfego para o rag-v2 (kubectl annotate --overwrite)
make k8s-demo              # 50 perguntas em http://localhost:8080/ask e a distribuição
make k8s-down              # apaga o cluster
```

Para inspecionar: `kubectl --context kind-llmops-recap -n llmops-recap get pods,svc,ingress`.

## Decisões

| Tema | Decisão |
|---|---|
| Porta | O nó kind expõe a porta 80 em `127.0.0.1:8080` do host (sem root, sem conflito com o gateway na 8000). |
| Versões | Nó `kindest/node:v1.35.8` (digest do release kind v0.33.0); ingress-nginx `controller-v1.15.1` pelo manifest oficial para kind, que suporta Kubernetes até 1.35. Qdrant `v1.20.3`, igual ao `compose.yaml`. |
| Imagem do app | Não há registry: `kind load docker-image llmops-recap-app:0.1.0` copia a imagem para o nó (`imagePullPolicy: IfNotPresent`). |
| Modelo (BGE-M3) | O cache do HF do host entra no nó por `extraMounts` e nos pods por `hostPath`, com `HF_HUB_OFFLINE=1`: nada é baixado no cluster. Por isso `k8s/kind-config.yaml` é um *template*: o `make k8s-up` troca `__REPO_DIR__` e `__HF_CACHE_DIR__` por caminhos absolutos em `runtime/kind-config.yaml`. |
| Índice | O Job `index-v1` (mesma imagem) carrega `data/index/embeddings.parquet` (montado via `extraMounts`) no Qdrant do cluster. O Qdrant usa `emptyDir`: se o pod reiniciar, rode `make k8s-up` de novo (ele refaz o Job). |
| Chaves | Secret `llm-keys` criado direto do `.env` (`kubectl create secret generic --from-env-file=.env --dry-run=client -o yaml \| kubectl apply -f -`); nunca vai para o disco nem para o git. `secret.example.yaml` só tem placeholders. As URLs do `.env` são sobrescritas pelo `env` dos Deployments. Aspas no `.env` viram parte do valor no Secret: escreva `CHAVE=valor` sem aspas. |
| MLflow | Fica fora do cluster. O RAG falha rápido ao procurar o MLflow e degrada: sem filtro de tópico (classificador) e com o prompt local de `rag.prompts`. Sem Feast também: sem reranking. |
| Probes | `startupProbe` em `/health` com até ~10 min para carregar o BGE-M3 em CPU; depois `readinessProbe` e `livenessProbe` curtas. |
| Variante | O serviço do RAG não põe header de variante (quem põe é o gateway); a demo conta o campo `variant` da resposta JSON. |

> O projeto ingress-nginx foi aposentado pela comunidade Kubernetes em 2026 (o
> `controller-v1.15.1` é um dos últimos releases). Serve bem para a aula; em produção,
> o caminho é a Gateway API.

`kubectl apply -f k8s/` **não** é o fluxo: `kind-config.yaml` não é um recurso do
Kubernetes e `secret.example.yaml` é só exemplo. Use `make k8s-up`.
