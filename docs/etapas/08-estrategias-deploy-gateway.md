# Etapa 08 — Estratégias de deploy (canary, blue-green, shadow)

[← Anterior](07-serving-vllm.md) · [Índice](../../README.md#etapas-da-aula) · [Próxima →](09-monitoramento-drift-evidently.md)

## Tema(s) do grupo

Estratégias de deploy (canary, blue-green, shadow).

## Conceito em 3 parágrafos

A avaliação offline (etapa 04) diz que a v2 recusa melhor e é um pouco menos relevante.
Mas o tráfego real nunca é igual ao golden set. **Estratégias de deploy** são formas de
expor uma versão nova ao mundo **controlando o risco**: quanto tráfego ela recebe, quão
rápido dá para voltar atrás e se o usuário chega a ver a resposta dela.

Nosso **gateway** fica na frente das duas variantes e muda de estratégia em tempo real por
uma API de administração (`PUT /admin/config`):
- **canary**: `canary_weight`% das requisições vão para a v2, sorteadas uma a uma. Começa
  pequeno (10%), observa, aumenta (50%), promove (100%). Se algo der errado, só uma fração
  dos usuários foi afetada.
- **blue-green**: 100% do tráfego vai para a variante `active`; a troca é instantânea e o
  rollback é a mesma operação no sentido contrário. As duas versões ficam no ar o tempo todo.
- **shadow**: a variante `active` responde ao usuário e a outra recebe uma **cópia** da
  requisição, depois da resposta, só para registro. Testa a v2 com tráfego real e **zero
  risco**: a falha ou a lentidão do shadow nunca afeta a resposta principal.

A configuração é validada antes de valer: `canary_weight: 150` ou um modo desconhecido
recebem **HTTP 422** e a configuração não muda. Cada chamada (inclusive as de shadow) vira
uma linha em `runtime/logs/requests.jsonl` com variante, tópico, `top_score`, latência e
status, que é a matéria-prima da etapa 09. O gateway também fala a API da OpenAI (modelo
`mlops-rag`), e é assim que o Open WebUI conversa com o RAG.

## Comandos (na mão)

Pré-requisito: a stack no ar, gateway em http://localhost:8000. Cada pergunta custa uma
chamada ao LLM (no shadow, duas).

**Qual LLM responde aqui.** O gateway não chama o LLM: quem chama são os containers
`rag-v1` e `rag-v2`, com o `LLM_PROVIDER` que o `.env` tinha quando eles foram criados. Os
comandos `curl` abaixo são os mesmos nos dois caminhos; muda só quem gera a resposta.

**Com GPU (padrão, RTX 4090):** v1 e v2 respondem com o Qwen do vLLM (`.env` padrão,
`LLM_PROVIDER=vllm`):

```bash
make up-gpu
```

**Sem GPU / API externa (alternativa):** v1 e v2 respondem com o provider de nuvem do `.env`
(`LLM_PROVIDER=openai` ou `gemini`, com a chave):

```bash
make up
```

Nos dois casos, v1 e v2 usam o **mesmo** LLM e diferem só pelo prompt. Para o canary
comparar dois LLMs, veja "Para ir além".

1. Veja a configuração atual do gateway:

   ```bash
   curl -s localhost:8000/admin/config
   ```

   Observe: `{"mode":"canary","canary_weight":10,"active":"v1"}` (o padrão do `.env`).

2. **Canary**: suba o peso da v2 para 50% e mande 10 perguntas, contando quem respondeu
   (header `X-Variant`):

   ```bash
   curl -s -X PUT localhost:8000/admin/config -H "Content-Type: application/json" \
     -d '{"mode": "canary", "canary_weight": 50}'
   for i in $(seq 10); do
     curl -s -o /dev/null -D - -X POST localhost:8000/ask -H "Content-Type: application/json" \
       -d '{"question": "O que é DVC e para que serve?"}' | grep -i '^x-variant'
   done | sort | uniq -c
   ```

   Observe: algo perto de 5 × v1 e 5 × v2, mas raramente exato: o peso é uma
   probabilidade sorteada a cada requisição, não uma cota.

3. **Blue-green** e **shadow**: troque tudo para a v2 de uma vez; depois deixe a v1
   respondendo e a v2 recebendo uma cópia.

   ```bash
   curl -s -X PUT localhost:8000/admin/config -H "Content-Type: application/json" \
     -d '{"mode": "blue_green", "active": "v2"}'
   curl -s -X PUT localhost:8000/admin/config -H "Content-Type: application/json" \
     -d '{"mode": "shadow", "active": "v1"}'
   curl -s -X POST localhost:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "Como funciona um deploy canary?"}' -o /dev/null -w '%{http_code}\n'
   sleep 20; tail -n 2 runtime/logs/requests.jsonl
   ```

   Observe: nas duas últimas linhas do log, a mesma pergunta respondida pela v1
   (`is_shadow` false) e copiada para a v2 (`is_shadow` true). Compare `top_score`,
   `latency_ms` e `status`. Se a cópia ainda não apareceu, rode o `tail` de novo. Com `jq`
   instalado, fica mais legível:

   ```bash
   tail -n 2 runtime/logs/requests.jsonl | jq -c '{variant, is_shadow, top_score, status}'
   ```

4. A validação: um peso impossível é recusado e a configuração não muda.

   ```bash
   curl -s -X PUT localhost:8000/admin/config -H "Content-Type: application/json" \
     -d '{"canary_weight": 150}' -w '\nHTTP %{http_code}\n'
   ```

   Observe: `HTTP 422` com o erro do campo `canary_weight`.

5. Volte ao estado inicial:

   ```bash
   curl -s -X PUT localhost:8000/admin/config -H "Content-Type: application/json" \
     -d '{"mode": "canary", "canary_weight": 10, "active": "v1"}'
   ```

**Visão guiada (opcional):** faz a sequência completa (histogramas com 20 perguntas a 10%
e 50%, blue-green 5 × 5, shadow com 3 perguntas) e restaura a configuração original no fim
(~56 chamadas ao LLM, no provider dos containers do RAG).

```bash
uv run python scripts/etapa_08.py
```

**Atalho / plano B:** roda essa visão guiada.

```bash
make etapa-08
```

## O que observar

- O `PUT /admin/config` devolvendo a configuração nova inteira: a mudança vale na próxima
  requisição, sem reiniciar nada.
- Com 10 amostras a proporção do canary oscila; o blue-green manda 100% para `active`.
- O shadow aparece no log alguns segundos **depois** da resposta principal (ele roda em
  background, com timeout próprio de 30 s).
- O mesmo pelo Swagger do gateway (http://localhost:8000/docs): `GET /admin/config` e um
  `PUT /admin/config` com `{"canary_weight": 150}` → 422.

## Onde está no código

- `src/llmops_recap/gateway/routing.py`: `GatewayConfig` (validação) e `choose_variant`
  (as três estratégias em 10 linhas).
- `src/llmops_recap/gateway/app.py`: `/ask`, `/admin/config`, o shadow em background com
  timeout próprio, o log JSONL e a API compatível com OpenAI (`/v1/chat/completions` com
  streaming SSE).
- `src/llmops_recap/rag/prompts.py`: a única diferença entre v1 e v2.
- `tests/gateway/test_routing.py` e `tests/gateway/test_app.py`: inclusive o teste de que
  um shadow que falha não afeta a resposta.
- `scripts/etapa_08.py`: o roteiro desta etapa.

## Pergunta para pensar

O sorteio do canary é por **requisição**. Num chat, isso significa que a mesma pessoa pode
receber a v1 numa mensagem e a v2 na seguinte. Quando isso é aceitável e quando você
precisaria fixar a variante por usuário (*sticky*)? Que métrica da etapa 04 você vigiaria
para decidir subir o canary de 10% para 50%?

## Para ir além

- Mude a configuração inicial do gateway pelo `.env` (vale quando o gateway é recriado,
  por exemplo no próximo `make up-gpu` ou `make up`):

  ```dotenv
  GATEWAY_MODE=canary
  CANARY_WEIGHT=30
  ACTIVE_VARIANT=v1
  ```

- Com GPU, faça o canary comparar nuvem (v1) com modelo local (v2), não só dois prompts: o
  `.env` fica com o provider de nuvem e a chave (a v1 usa esse) e a variável
  `RAG_V2_LLM_PROVIDER` do `compose.gpu.yaml` põe só a v2 no vLLM:

  ```dotenv
  LLM_PROVIDER=openai
  OPENAI_API_KEY=sua-chave-openai
  ```

  ```bash
  RAG_V2_LLM_PROVIDER=vllm make up-gpu
  ```
- O mesmo canary feito pelo ingress do Kubernetes: [bônus](bonus-kubernetes.md).
