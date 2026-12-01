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

## Comando

```bash
make etapa-08
```

Roda `scripts/etapa_08.py` contra o gateway em http://localhost:8000. Faz ~56 chamadas ao
LLM (cada pergunta custa uma; no shadow, duas) e restaura a configuração original no fim.

## O que observar

- **Seção 1**: a configuração inicial, `{'mode': 'canary', 'canary_weight': 10, 'active': 'v1'}`.
- **Seções 2 e 3 (canary)**: os `PUT /admin/config` e o histograma de `X-Variant` em 20
  perguntas, com 10% e depois 50%. Com 20 amostras a proporção oscila: o peso é uma
  probabilidade, não uma cota.
- **Seção 4 (blue-green)**: 5 de 5 na v1, a troca `active=v2`, 5 de 5 na v2.
- **Seção 5 (shadow)**: 3 perguntas respondidas pela v1 e, alguns segundos depois, as
  cópias da v2 aparecendo no log com `shadow True`. Compare `top_score` e `status` das
  duas.
- **Seção 6**: a configuração original restaurada.
- Ao vivo, no Swagger do gateway (http://localhost:8000/docs): `GET /admin/config` e um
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

- Mude a configuração inicial do gateway pelo `.env`: `GATEWAY_MODE`, `CANARY_WEIGHT` e
  `ACTIVE_VARIANT`.
- Com GPU, `RAG_V2_LLM_PROVIDER=vllm make up-gpu` faz o canary comparar nuvem (v1) com
  modelo local (v2), não só dois prompts.
- O mesmo canary feito pelo ingress do Kubernetes: [bônus](bonus-kubernetes.md).
