# LLMOps Recap Practice — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Construir o repo da aula final: um assistente RAG sobre docs de ferramentas MLOps, operado de ponta a ponta com DVC, GE/Pytest, Feast, Prefect, MLflow, SHAP, vLLM, gateway de deploy, Evidently, CI/CML e MCP + Open WebUI, executável via `make etapa-NN`.

**Architecture:** Pacote Python único `src/llmops_recap/` com módulos por responsabilidade (dados, índice, classificador, RAG, gateway, monitoramento, MCP). Serviços orquestrados por `compose.yaml` (núcleo CPU) + `compose.gpu.yaml` (vLLM + embeddings CUDA). Toda dependência externa (LLM, Qdrant, MLflow) é injetável para que os testes unitários rodem sem serviços.

**Tech Stack:** Python 3.11, uv, FastAPI, openai SDK, sentence-transformers (BAAI/bge-m3), qdrant-client, DVC, great-expectations, feast, prefect, mlflow ≥3, scikit-learn, shap, evidently, fastmcp, Open WebUI, vLLM, Docker Compose, GitHub Actions + CML, kind.

**Spec:** `docs/superpowers/specs/2026-11-30-llmops-recap-design.md`

## Global Constraints

- Python **3.11**, gerenciado por **uv** (`pyproject.toml` + `uv.lock` commitado). Layout `src/llmops_recap/`.
- Docs (`README.md`, `docs/etapas/*.md`, `ROTEIRO-MONITOR.md`) em **PT-BR com acentuação correta**; código, comentários, identificadores e mensagens de commit em **inglês**.
- Versões **pinadas**: dependências via lock; imagens Docker com tag exata (nunca `latest`). Escolher a versão estável mais recente no momento da implementação e confirmar que a API usada existe nela.
- `LLM_PROVIDER ∈ {openai, gemini, vllm}`; um único client `openai.OpenAI`. Gemini base URL: `https://generativelanguage.googleapis.com/v1beta/openai/`. vLLM base URL padrão `http://localhost:8001/v1`.
- Modelos padrão (sobrescrevíveis por env): openai `gpt-4.1-mini`, gemini `gemini-2.5-flash`, vllm `Qwen/Qwen2.5-7B-Instruct-AWQ`. Embedding `BAAI/bge-m3` (dense, dim 1024).
- `compose.yaml` **não** pode referenciar GPU; tudo de GPU vive em `compose.gpu.yaml`.
- Portas: gateway 8000, vLLM 8001, rag-v1 8101, rag-v2 8102, MLflow 5000, Prefect 4200, Qdrant 6333, MinIO 9000/9001, MCP 8765, Open WebUI 3000.
- Os 13 slugs de tópico (fonte única `llmops_recap.topics.TOPICS`): `kubernetes, mcp, data-validation, experiment-tracking, dvc, pipelines, feature-store, model-registry, cicd, serving, deploy-strategies, monitoring, explainability`.
- Testes unitários (`pytest -m "not integration"`) rodam **sem** Docker, GPU, rede ou chave de API (Qdrant `:memory:`, MLflow em `tmp_path`, `prefect_test_harness`, embedder e LLM falsos).
- Nada é publicado externamente (HF, GitHub) pelo agente; scripts de publicação existem para o grupo rodar.
- Sem sudo: nenhum script de setup pode exigir root.

## Review Focus

1. **Chave de API ausente/inválida ou sem cota** → o RAG responde HTTP 503 com mensagem nomeando o provider e sugerindo trocar `LLM_PROVIDER`; `make doctor` detecta antes da aula. (Task 1, Task 7)
2. **Notebook sem GPU** → `make up` sobe tudo, embedder cai para CPU; `LLM_PROVIDER=vllm` sem vLLM rodando gera erro claro, não stack trace. (Task 3, Task 11)
3. **Open WebUI envia `stream: true`** ao endpoint OpenAI-compatível do gateway → resposta SSE válida terminada em `data: [DONE]`. (Task 9)
4. **Fork sem secret de API no CI** → avaliação roda só retrieval (hit@k), CML comenta "judge skipped"; o job não falha por isso. (Task 6, Task 13)
5. **Configuração inválida do gateway via MCP/admin** (canary 150, modo desconhecido) → 422 e config inalterada; falha ou timeout do **shadow** nunca afeta a resposta primária. (Task 9, Task 12)

---

## File Structure

```
pyproject.toml, uv.lock, Makefile, .env.example, compose.yaml, compose.gpu.yaml
.dvc/config                      # remotes: public (http, default) + minio
data/corpus/raw/{v1,v2}/*.md     # DVC
data/corpus/chunks.parquet       # DVC (output de chunking)
data/index/embeddings.parquet    # DVC (embeddings pré-computados)
data/golden/golden_set.jsonl     # DVC
data/golden/topic_train.jsonl    # DVC
data/traffic/{reference,drift}_questions.jsonl
feature_repo/                    # Feast
src/llmops_recap/
  config.py  topics.py  llm.py
  ingest/chunking.py  ingest/corpus.py
  validation/expectations.py
  index/embeddings.py  index/store.py
  features/store.py
  classifier/train.py  classifier/explain.py
  tracking/registry.py
  evaluation/evaluate.py  evaluation/judge.py
  rag/prompts.py  rag/pipeline.py  rag/service.py
  gateway/routing.py  gateway/app.py
  monitoring/traffic.py  monitoring/drift.py
  pipelines/flows.py
  mcp_server/server.py
scripts/ build_corpus.py  gen_topic_data.py  doctor.py  setup.sh  publish_dvc_store.sh  cml_report.py
docker/ app.Dockerfile
.github/workflows/ci.yml
k8s/ kind-config.yaml  rag-v1.yaml  rag-v2.yaml  ingress-canary.yaml
docs/etapas/00..11-*.md, docs/etapas/bonus-kubernetes.md, ROTEIRO-MONITOR.md, README.md
tests/ (espelha src/)
```

---

### Task 1: Scaffold, config e client LLM

**Files:**
- Create: `pyproject.toml`, `Makefile` (alvos `setup`, `test`, `lint`), `.env.example`, `.gitignore`, `src/llmops_recap/{__init__,config,topics,llm}.py`
- Test: `tests/test_config.py`, `tests/test_llm.py`

**Interfaces:**
- Produces:
  - `topics.TOPICS: tuple[str, ...]` (13 slugs da Global Constraints, nessa ordem)
  - `config.Settings` (pydantic-settings, lê `.env`): `llm_provider: Literal["openai","gemini","vllm"]="openai"`, `openai_api_key: str|None`, `gemini_api_key: str|None`, `vllm_base_url: str`, `llm_model: str|None` (None → padrão do provider), `judge_model: str|None`, `embedding_model="BAAI/bge-m3"`, `embedding_device: Literal["auto","cpu","cuda"]="auto"`, `qdrant_url="http://localhost:6333"`, `qdrant_collection="mlops_docs"`, `mlflow_tracking_uri="http://localhost:5000"`, `rag_variant: Literal["v1","v2"]="v1"`, `gateway_log_path="runtime/logs/requests.jsonl"`; propriedade `resolved_model -> str`.
  - `llm.LLMError(Exception)` com atributo `provider`.
  - `llm.get_client(settings) -> openai.OpenAI`
  - `llm.chat(messages: list[dict], settings: Settings, *, client=None, model: str|None=None, temperature=0.0) -> str` — converte `openai.AuthenticationError/RateLimitError/APIConnectionError` em `LLMError` com mensagem em PT-BR: `"Falha no provider '{provider}': {motivo}. Verifique a chave ou troque LLM_PROVIDER no .env."`

- [ ] **Step 1: Testes que falham**

```python
def test_resolved_model_defaults():
    assert Settings(llm_provider="gemini", gemini_api_key="x").resolved_model == "gemini-2.5-flash"
    assert Settings(llm_provider="vllm").resolved_model == "Qwen/Qwen2.5-7B-Instruct-AWQ"

def test_gemini_client_uses_openai_compatible_base_url():
    c = get_client(Settings(llm_provider="gemini", gemini_api_key="k"))
    assert str(c.base_url).startswith("https://generativelanguage.googleapis.com/v1beta/openai")

def test_missing_key_raises_llm_error():
    with pytest.raises(LLMError, match="openai"):
        get_client(Settings(llm_provider="openai", openai_api_key=None))

def test_chat_wraps_connection_error(fake_client_raising_connection_error):
    with pytest.raises(LLMError, match="LLM_PROVIDER"):
        chat([{"role": "user", "content": "oi"}], Settings(llm_provider="vllm"), client=fake_client_raising_connection_error)

def test_topics_has_13_unique():
    assert len(set(TOPICS)) == 13
```

- [ ] **Step 2:** `uv run pytest tests/test_config.py tests/test_llm.py -v` → FAIL (import error)
- [ ] **Step 3:** Implementar os módulos acima. `vllm` usa `api_key="EMPTY"`.
- [ ] **Step 4:** Mesmo comando → PASS; `uv run ruff check .` limpo.
- [ ] **Step 5:** Commit `feat: scaffold project with settings and provider-agnostic LLM client`

---

### Task 2: Corpus, chunking, DVC e validação de dados

**Files:**
- Create: `scripts/build_corpus.py`, `src/llmops_recap/ingest/{chunking,corpus}.py`, `src/llmops_recap/validation/expectations.py`, `.dvc/config`, `data/corpus/raw/v1.dvc`, `data/corpus/raw/v2.dvc`, `scripts/publish_dvc_store.sh`
- Test: `tests/ingest/test_chunking.py`, `tests/validation/test_expectations.py`

**Interfaces:**
- Consumes: `TOPICS`
- Produces:
  - `chunking.Chunk` (dataclass frozen): `chunk_id: str` (sha1 de `source + ordinal`, 16 hex), `text: str`, `source: str` (caminho relativo), `topic: str`, `lang: Literal["en","pt"]`, `updated_at: date`
  - `chunking.chunk_markdown(text: str, *, source: str, topic: str, lang="en", updated_at: date, max_chars=1500, overlap=200) -> list[Chunk]` — quebra por headings `#`/`##` primeiro, depois janela de caracteres.
  - `corpus.load_corpus(version: Literal["v1","v2"], root=Path("data/corpus/raw")) -> pd.DataFrame` (colunas = campos de `Chunk`); tópico de cada arquivo vem de `data/corpus/raw/{v}/manifest.json` `{arquivo: topic}`.
  - `expectations.validate_chunks(df) -> ValidationResult(success: bool, failures: list[str])` usando GE com: `chunk_id` único e não nulo; `len(text)` entre 50 e 2000; `topic ∈ TOPICS`; `lang ∈ {en,pt}`.
- `build_corpus.py`: baixa markdown das docs oficiais (repos GitHub, **commit pinado** por ferramenta, só licença Apache-2.0/MIT/CC-BY) para `v1` (≈ 10 tópicos) e `v2` (= v1 + docs de `serving` e `feature-store` + atualizações), gera `manifest.json`; ≈200–400 chunks no total. Rodado uma vez pelos mantenedores; resultado versionado com DVC.
- `.dvc/config`: remote `public` (default) `url = https://huggingface.co/datasets/CHANGE_ME/llmops-recap/resolve/main/dvc-store` e remote `minio` (`s3://dvc`, `endpointurl http://localhost:9000`).

- [ ] **Step 1: Testes que falham**

```python
def test_chunks_respect_max_chars_and_ids_are_stable():
    text = "# A\n" + "x" * 4000 + "\n## B\nshort but long enough " * 5
    a = chunk_markdown(text, source="mlflow/a.md", topic="experiment-tracking", updated_at=date(2026,1,1))
    b = chunk_markdown(text, source="mlflow/a.md", topic="experiment-tracking", updated_at=date(2026,1,1))
    assert all(len(c.text) <= 1500 for c in a)
    assert [c.chunk_id for c in a] == [c.chunk_id for c in b]

def test_validation_flags_unknown_topic_and_short_text():
    df = make_df([{"text": "tiny", "topic": "astrology"}])
    r = validate_chunks(df)
    assert not r.success
    assert any("topic" in f for f in r.failures) and any("text" in f for f in r.failures)

def test_validation_passes_on_good_df(): ...  # 3 linhas válidas → success True
```

- [ ] **Step 2:** `uv run pytest tests/ingest tests/validation -v` → FAIL
- [ ] **Step 3:** Implementar. `make etapa-01` = `dvc pull` + `dvc diff` v1→v2 resumido + `pytest tests/validation -v` + script que valida `chunks.parquet` e imprime o relatório GE.
- [ ] **Step 4:** PASS; `dvc status` sem erro.
- [ ] **Step 5:** Commit `feat: corpus build, chunking, DVC remotes and GE validation`

---

### Task 3: Embeddings e índice Qdrant

**Files:**
- Create: `src/llmops_recap/index/{embeddings,store}.py`
- Test: `tests/index/test_store.py`

**Interfaces:**
- Consumes: `Chunk`/DataFrame de chunks, `Settings`
- Produces:
  - `embeddings.Embedder(Protocol)`: `dim: int`; `encode(texts: list[str]) -> np.ndarray` (float32, L2-normalizado)
  - `embeddings.BgeM3Embedder(settings)` — device `auto` → cuda se `torch.cuda.is_available()` senão cpu; loga o device escolhido.
  - `store.Hit` (dataclass): `chunk_id, text, source, topic, score: float`
  - `store.build_index(df, embeddings: np.ndarray, client: QdrantClient, collection: str) -> int` (recria a coleção, payload = campos do chunk, retorna nº de pontos)
  - `store.export_embeddings(df, embedder, path) / store.load_embeddings(path) -> tuple[pd.DataFrame, np.ndarray]` (parquet `data/index/embeddings.parquet`)
  - `store.search(query: str, *, embedder, client, collection, k=5, topic: str|None=None) -> list[Hit]` (filtro por payload `topic` quando dado)

- [ ] **Step 1: Testes que falham** (usar `QdrantClient(":memory:")` e `FakeEmbedder` determinístico por hash em `tests/conftest.py`)

```python
def test_search_returns_k_hits_sorted(index_with_10_chunks):
    hits = search("mlflow tracking", embedder=fake, client=c, collection="t", k=3)
    assert len(hits) == 3 and hits[0].score >= hits[1].score

def test_topic_filter(index_with_10_chunks):
    hits = search("x", embedder=fake, client=c, collection="t", k=10, topic="dvc")
    assert hits and all(h.topic == "dvc" for h in hits)

def test_embeddings_roundtrip(tmp_path): ...  # export → load preserva shape e chunk_ids
```

- [ ] **Step 2:** FAIL → **Step 3:** implementar → **Step 4:** PASS
- [ ] **Step 5:** Commit `feat: BGE-M3 embedder and Qdrant index`

---

### Task 4: Feature Store (Feast) e reranking

**Files:**
- Create: `feature_repo/{feature_store.yaml,definitions.py}`, `src/llmops_recap/features/store.py`
- Test: `tests/features/test_features.py`

**Interfaces:**
- Consumes: DataFrame de chunks, `Hit`
- Produces:
  - Feast: entity `chunk` (join key `chunk_id`), FeatureView `chunk_stats` com `n_chars: Int64`, `freshness_days: Int64`, `source_quality: Float32` (0–1, tabela fixa por domínio de origem em `definitions.py`); offline = parquet `data/features/chunk_stats.parquet`, online = SQLite local.
  - `features.store.compute_chunk_stats(df, today: date) -> pd.DataFrame`
  - `features.store.materialize(repo_path="feature_repo") -> None`
  - `features.store.rerank(hits: list[Hit], stats: pd.DataFrame) -> list[Hit]` — `score' = score * (1 + 0.1*source_quality) * (1 - min(freshness_days, 365)/3650)`; reordena.
  - `features.store.get_online_stats(chunk_ids: list[str], repo_path) -> pd.DataFrame`

- [ ] **Step 1: Testes**

```python
def test_rerank_prefers_quality_on_tie():
    hits = [Hit("a","t","s","dvc",0.8), Hit("b","t","s","dvc",0.8)]
    stats = pd.DataFrame({"chunk_id":["a","b"],"source_quality":[0.2,0.9],"freshness_days":[10,10],"n_chars":[100,100]})
    assert [h.chunk_id for h in rerank(hits, stats)] == ["b","a"]

def test_feast_apply_and_online_roundtrip(tmp_path): ...  # apply + materialize + get_online_stats devolve as 3 features
```

- [ ] **Step 2–4:** FAIL → implementar → PASS. `make etapa-02` = `feast apply`, `feast materialize-incremental`, imprime features online de 3 chunks.
- [ ] **Step 5:** Commit `feat: Feast chunk features and reranking`

---

### Task 5: Classificador de tópico, fairness e SHAP

**Files:**
- Create: `scripts/gen_topic_data.py`, `src/llmops_recap/classifier/{train,explain}.py`
- Test: `tests/classifier/test_classifier.py`

**Interfaces:**
- Consumes: `TOPICS`, `llm.chat` (só no script gerador)
- Produces:
  - `data/golden/topic_train.jsonl`: `{"question", "topic", "lang"}`, ≈45 perguntas por tópico, **só PT-BR** (130 manuais + geradas via LLM pelo script, revisadas, versionado em DVC).
  - `train.train_topic_classifier(df) -> sklearn.Pipeline` (TfidfVectorizer word 1–2-gram + LogisticRegression, `random_state=42`)
  - `train.evaluate_classifier(model, df) -> dict` com `accuracy`, `accuracy_by_topic`, `best_topic`, `worst_topic`, `fairness_gap = acc(best) - acc(worst)`
  - `train.predict_topic(model, question) -> tuple[str, float]` (classe, proba)
  - `explain.explain_question(model, question, top_n=8) -> list[tuple[str, float]]` (tokens e valores SHAP para a classe prevista, `shap.LinearExplainer`)
  - `explain.save_shap_summary(model, df, path) -> Path` (PNG)

- [ ] **Step 1: Testes** (fixture com 13×6 perguntas sintéticas com palavras-chave por tópico)

```python
def test_classifier_learns_keywords(train_df):
    m = train_topic_classifier(train_df)
    assert predict_topic(m, "como versionar dados com dvc push?")[0] == "dvc"

def test_fairness_gap_reported(train_df):
    r = evaluate_classifier(train_topic_classifier(train_df), train_df)
    assert set(r) >= {"accuracy","accuracy_by_topic","best_topic","worst_topic","fairness_gap"}

def test_shap_top_token_is_keyword(train_df):
    toks = explain_question(train_topic_classifier(train_df), "canary deploy rollout")
    assert any(t in {"canary","deploy","rollout"} for t, _ in toks[:3])
```

- [ ] **Step 2–4:** FAIL → implementar → PASS
- [ ] **Step 5:** Commit `feat: topic classifier with fairness metrics and SHAP`

---

### Task 6: MLflow tracking, registry e avaliação RAG

**Files:**
- Create: `src/llmops_recap/tracking/registry.py`, `src/llmops_recap/evaluation/{evaluate,judge}.py`, `data/golden/golden_set.jsonl` (~48 itens: 33 diretos + 15 difíceis — 6 paráfrases PT/EN, 4 que combinam duas docs, 5 fora do corpus), `reports/baseline_metrics.json`
- Test: `tests/tracking/test_registry.py`, `tests/evaluation/test_evaluate.py`

**Interfaces:**
- Consumes: Task 5 (`train_topic_classifier`, `evaluate_classifier`, `save_shap_summary`), `Settings`, `llm.chat`
- Produces:
  - golden set: `{"question", "expected_sources": [str], "topic", "lang", "out_of_scope"?: bool}` — `out_of_scope` é opcional (default `false`); itens fora do corpus (Terraform, LangChain, Airflow, Spark, Kafka) têm `out_of_scope: true`, `expected_sources: []` e `topic: null`, e o esperado é o assistente recusar.
  - `registry.CLASSIFIER_NAME = "topic-classifier"`, `registry.PROMPT_NAME = "rag-system"`
  - `registry.log_and_register_classifier(model, metrics: dict, shap_png: Path, *, promote_if_better=True) -> str` (versão) — run no experimento `topic-classifier`; seta alias `champion` só se `accuracy` ≥ a do champion atual.
  - `registry.load_champion_classifier() -> Pipeline`
  - `registry.register_prompts(prompts: dict[str,str]) -> dict[str,int]` — registra `v1`/`v2` no Prompt Registry com aliases `v1`/`v2`.
  - `registry.load_prompt(variant) -> str` — fallback para `rag.prompts.PROMPTS[variant]` se MLflow indisponível (log de aviso).
  - `judge.judge_answer(question, context, answer, settings, *, client=None) -> JudgeScore(faithfulness: int, relevance: int, refused: bool|None = None)` (LLM devolve JSON; parse tolerante; valores clampados 1–5; `refused` aceita bool, 0/1 ou "true"/"false" e fica `None` se ausente)
  - `evaluate.EvalResult(variant, n, hit_at_k, faithfulness: float|None, relevance: float|None, judge_skipped: bool, refusal_accuracy: float|None = None)` — `hit_at_k`, `faithfulness` e `relevance` consideram só itens dentro do escopo; `refusal_accuracy` = fração dos itens `out_of_scope` cuja resposta é uma recusa ("não sei"/"I don't know" ou equivalente), decidida pelo `refused` do judge ou, sem judge (ou sem o campo), pela heurística de frases PT/EN `evaluate.is_refusal`; `None` se o golden set não tiver itens fora do escopo.
  - `evaluate.run_evaluation(variant, *, answer_fn, settings, golden_path, k=5, use_judge: bool|None=None) -> EvalResult` — `use_judge=None` → só usa judge se houver chave do provider; loga params (`variant`, `provider`, `model`, `prompt_sha`) e métricas (`hit_at_k`, `n`, `refusal_accuracy`, `faithfulness`, `relevance`) num run MLflow `rag-eval`; escreve `reports/metrics_{variant}.json` (inclui `k` e `n_out_of_scope`).

- [ ] **Step 1: Testes** (MLflow `file://{tmp_path}`)

```python
def test_champion_alias_only_moves_when_better(tmp_mlflow, model):
    v1 = log_and_register_classifier(model, {"accuracy": 0.8}, png)
    v2 = log_and_register_classifier(model, {"accuracy": 0.7}, png)
    assert champion_version() == v1

def test_eval_without_key_skips_judge(fake_answer_fn, golden_small):
    r = run_evaluation("v1", answer_fn=fake_answer_fn, settings=Settings(openai_api_key=None), golden_path=golden_small)
    assert r.judge_skipped and r.faithfulness is None and 0 <= r.hit_at_k <= 1

def test_judge_parses_and_clamps(fake_client_returning('{"faithfulness": 9, "relevance": "4"}')):
    assert judge_answer("q","c","a", s, client=fc) == JudgeScore(5, 4)

def test_hit_at_k_ignores_out_of_scope_items(answer_fn_with_oos, golden_with_oos): ...  # hit@k só nos itens no escopo; refusal_accuracy pela heurística
def test_judge_parses_refused_flag(fake_client_returning): ...                         # true/"true"/1/yes → True; ausente → None
```

- [ ] **Step 2–4:** FAIL → implementar → PASS
- [ ] **Step 5:** Commit `feat: MLflow tracking, registry for classifier and prompts, RAG evaluation`

---

### Task 7: Pipeline RAG e serviço FastAPI

**Files:**
- Create: `src/llmops_recap/rag/{prompts,pipeline,service}.py`
- Test: `tests/rag/test_pipeline.py`, `tests/rag/test_service.py`

**Interfaces:**
- Consumes: `search`, `rerank`, `get_online_stats`, `load_champion_classifier`, `predict_topic`, `load_prompt`, `llm.chat`, `LLMError`
- Produces:
  - `prompts.PROMPTS = {"v1": ..., "v2": ...}` — v1: responder usando o contexto; v2: responder no idioma da pergunta, citar fontes `[n]`, dizer "não sei com base na documentação" se fora do contexto.
  - `pipeline.RagAnswer` (pydantic): `answer, variant, topic: str|None, topic_proba: float, hits: list[Hit], latency_ms: float, provider, model`
  - `pipeline.RagPipeline(settings, *, embedder, qdrant, classifier, llm_client=None, feature_repo="feature_repo")` com `.answer(question: str) -> RagAnswer` — filtra por tópico só se `proba ≥ 0.6`; se o filtro retornar 0 hits, busca sem filtro.
  - `service.create_app(pipeline: RagPipeline) -> FastAPI`: `POST /ask {"question"} -> RagAnswer`; `GET /health -> {"status","variant","provider","model"}`; `LLMError` → 503 `{"detail": <mensagem PT-BR>}`; pergunta vazia → 422.

- [ ] **Step 1: Testes**

```python
def test_low_confidence_topic_disables_filter(pipeline_with_fakes): ...   # proba 0.3 → search chamado com topic=None
def test_empty_filtered_result_falls_back(pipeline_with_fakes): ...       # 0 hits com filtro → 2ª busca sem filtro
def test_llm_error_maps_to_503(client_with_failing_llm):
    r = client.post("/ask", json={"question": "o que é dvc?"})
    assert r.status_code == 503 and "LLM_PROVIDER" in r.json()["detail"]
def test_empty_question_422(client): assert client.post("/ask", json={"question": ""}).status_code == 422
```

- [ ] **Step 2–4:** FAIL → implementar → PASS
- [ ] **Step 5:** Commit `feat: RAG pipeline and FastAPI service`

---

### Task 8: Flows Prefect

**Files:**
- Create: `src/llmops_recap/pipelines/flows.py`
- Test: `tests/pipelines/test_flows.py`

**Interfaces:**
- Consumes: Tasks 2–6
- Produces (flows Prefect, cada task Prefect nomeada para aparecer bem na UI):
  - `indexing_flow(corpus_version="v1", use_precomputed=True) -> int` — load → chunk → `validate_chunks` (falha → `ValueError` e flow FAILED) → features+materialize → embeddings (pré-computados ou recalculados) → `build_index`
  - `training_flow() -> str` — treina, avalia, SHAP, `log_and_register_classifier`
  - `evaluation_flow(variant="v1") -> EvalResult`
  - CLI: `python -m llmops_recap.pipelines.flows {index|train|evaluate} [--version v2] [--variant v2]`

- [ ] **Step 1: Testes** (`prefect_test_harness`, dependências falsas via monkeypatch)

```python
def test_indexing_flow_fails_on_invalid_chunks(monkeypatch): ...  # validate retorna success False → flow state failed
def test_indexing_flow_returns_point_count(monkeypatch): ...
```

- [ ] **Step 2–4:** FAIL → implementar → PASS. `make etapa-03` roda `index` e `train` e imprime a URL `http://localhost:4200`.
- [ ] **Step 5:** Commit `feat: Prefect indexing, training and evaluation flows`

---

### Task 9: Gateway de deploy (canary / blue-green / shadow)

**Files:**
- Create: `src/llmops_recap/gateway/{routing,app}.py`
- Test: `tests/gateway/test_routing.py`, `tests/gateway/test_app.py`

**Interfaces:**
- Consumes: contrato HTTP de `rag/service.py` (`POST /ask`)
- Produces:
  - `routing.GatewayConfig` (pydantic): `mode: Literal["canary","blue_green","shadow"]="canary"`, `canary_weight: int = Field(10, ge=0, le=100)`, `active: Literal["v1","v2"]="v1"`
  - `routing.choose_variant(cfg, r: float) -> tuple[str, str|None]` (primária, shadow): canary → `v2` se `r*100 < canary_weight`; blue_green → `(active, None)`; shadow → `(active, outra)`
  - `app.create_app(upstreams: dict[str,str], cfg: GatewayConfig, log_path: Path, http_client=None) -> FastAPI`:
    - `POST /ask` → proxy; header `X-Variant`; shadow disparado em background (timeout 30 s), erro de shadow só logado.
    - `GET/PUT /admin/config` (PUT inválido → 422, config inalterada)
    - `GET /v1/models` → `[{"id": "mlops-rag"}]`; `POST /v1/chat/completions` (última mensagem `user` vira pergunta; `stream: false` → objeto `chat.completion`; `stream: true` → SSE com um chunk de conteúdo + chunk final + `data: [DONE]`; resposta inclui fontes ao fim)
    - Log JSONL por requisição: `ts, variant, is_shadow, question_len, topic, topic_proba, top_score, latency_ms, status`

- [ ] **Step 1: Testes**

```python
@pytest.mark.parametrize("w,r,exp", [(10, 0.05, "v2"), (10, 0.5, "v1"), (0, 0.0, "v1"), (100, 0.99, "v2")])
def test_canary(w, r, exp): assert choose_variant(GatewayConfig(canary_weight=w), r)[0] == exp
def test_shadow_returns_both(): assert choose_variant(GatewayConfig(mode="shadow", active="v1"), .5) == ("v1","v2")
def test_invalid_put_keeps_config(client):
    assert client.put("/admin/config", json={"canary_weight": 150}).status_code == 422
    assert client.get("/admin/config").json()["canary_weight"] == 10
def test_shadow_failure_does_not_affect_primary(client_shadow_v2_down): assert client.post("/ask", json={"question":"q"}).status_code == 200
def test_openai_stream_ends_with_done(client):
    body = client.post("/v1/chat/completions", json={"model":"mlops-rag","stream":True,"messages":[{"role":"user","content":"q"}]}).text
    assert body.strip().endswith("data: [DONE]")
def test_request_is_logged(client, tmp_path): ...
```

- [ ] **Step 2–4:** FAIL → implementar (upstreams via `httpx.AsyncClient`, mock com `httpx.MockTransport`) → PASS
- [ ] **Step 5:** Commit `feat: deploy gateway with canary, blue-green, shadow and OpenAI-compatible endpoint`

---

### Task 10: Gerador de tráfego e drift com Evidently

**Files:**
- Create: `src/llmops_recap/monitoring/{traffic,drift}.py`, `data/traffic/{reference,drift}_questions.jsonl`
- Test: `tests/monitoring/test_drift.py`

**Interfaces:**
- Consumes: log JSONL do gateway (Task 9)
- Produces:
  - `traffic.send_traffic(gateway_url, questions_path, n=50, concurrency=4, tag: str) -> int` (marca `tag` = `reference`|`current` num header `X-Traffic-Tag`, que o gateway grava no log como `traffic_tag`)
  - `drift.DriftSummary(drift_detected: bool, drifted_columns: list[str], report_path: Path)`
  - `drift.build_drift_report(log_path, out_html, *, reference_tag="reference", current_tag="current") -> DriftSummary` — `DataDriftPreset` em `topic` (categórica), `question_len`, `top_score`, `latency_ms`. Perguntas de drift = assuntos fora do corpus (Terraform, Spark, LangChain…) → `top_score` cai e `topic` muda.
  - CLI: `python -m llmops_recap.monitoring.drift --log runtime/logs/requests.jsonl --out reports/drift.html`

- [ ] **Step 1: Testes**

```python
def test_detects_drift_on_shifted_scores(tmp_path): ...   # ref top_score ~0.8, current ~0.3 → "top_score" em drifted_columns
def test_no_drift_on_same_distribution(tmp_path): ...
```

> Nota: o campo `traffic_tag` também precisa ser adicionado ao log do gateway (Task 9 `app.py`) — incluir nesta task com teste em `tests/gateway/test_app.py::test_traffic_tag_logged`.

- [ ] **Step 2–4:** FAIL → implementar → PASS
- [ ] **Step 5:** Commit `feat: traffic generator and Evidently drift report`

---

### Task 11: Compose, imagens, setup e doctor

**Files:**
- Create: `docker/app.Dockerfile`, `compose.yaml`, `compose.gpu.yaml`, `scripts/setup.sh`, `scripts/doctor.py`; Modify: `Makefile`
- Test: `tests/test_doctor.py`; verificação de integração manual (abaixo)

**Interfaces:**
- Consumes: todos os serviços acima
- Produces:
  - `compose.yaml`: `qdrant`, `mlflow` (SQLite + volume de artefatos), `prefect`, `minio`, `rag-v1`/`rag-v2` (mesma imagem, `RAG_VARIANT`), `gateway`, `mcp`, `open-webui` (com `OPENAI_API_BASE_URLS` incluindo o gateway e o provider) — sem GPU.
  - `compose.gpu.yaml`: serviço `vllm` (`vllm/vllm-openai:<tag pinada>`, `--model Qwen/Qwen2.5-7B-Instruct-AWQ --gpu-memory-utilization 0.6 --max-model-len 8192 --enable-auto-tool-choice --tool-call-parser hermes`, porta 8001, cache HF em volume) e override `EMBEDDING_DEVICE=cuda` + reserva de GPU para `rag-v1`/`rag-v2`.
  - `Makefile`: `setup` (uv sync, `dvc pull -r public`, `docker compose pull`, pré-download BGE-M3), `doctor`, `up`, `up-gpu` (`-f compose.yaml -f compose.gpu.yaml`), `down`, `reset`, `test`, `etapa-00`…`etapa-11`.
  - `scripts/doctor.py` → função `run_checks(settings) -> list[Check(name, ok, hint)]`: docker + compose v2 acessíveis sem sudo; portas livres; `.env` existe; chave do provider válida (`client.models.list()`); `nvidia-smi` presente → sugere `make up-gpu` senão `make up` + `LLM_PROVIDER` ≠ vllm; dados DVC presentes; ≥ 30 GB livres. Saída colorida ✅/❌ com dica PT-BR; exit code ≠ 0 se algo crítico falhar.

- [ ] **Step 1: Testes do doctor**

```python
def test_vllm_without_gpu_is_critical(monkeypatch):
    monkeypatch.setattr(doctor, "has_nvidia_gpu", lambda: False)
    checks = run_checks(Settings(llm_provider="vllm"))
    assert any(not c.ok and "LLM_PROVIDER" in c.hint for c in checks)
```

- [ ] **Step 2–4:** FAIL → implementar → PASS
- [ ] **Step 5: Verificação de integração** (marcar testes `@pytest.mark.integration`)
  - `make up` numa máquina sem usar GPU → `curl localhost:8000/ask -d '{"question":"o que é dvc?"}'` retorna 200 com `X-Variant`
  - `docker compose config` em `compose.yaml` não contém `nvidia`
  - Em máquina com 4090: `make up-gpu` + `LLM_PROVIDER=vllm` → mesma chamada retorna 200
- [ ] **Step 6:** Commit `feat: docker compose stacks, setup and doctor`

---

### Task 12: Servidor MCP e integração Open WebUI

**Files:**
- Create: `src/llmops_recap/mcp_server/server.py`; Modify: `compose.yaml` (serviço `mcp`, conexão MCP no Open WebUI)
- Test: `tests/mcp_server/test_server.py`

**Interfaces:**
- Consumes: gateway HTTP (`/ask`, `/admin/config`), `search`, MLflow client
- Produces (FastMCP, transporte streamable HTTP em `:8765/mcp`), tools com docstrings em inglês claras para o LLM:
  - `ask(question: str) -> dict` (via gateway, inclui `variant` e fontes)
  - `search_docs(query: str, k: int = 5, topic: str | None = None) -> list[dict]`
  - `list_runs(experiment: str = "rag-eval", max_results: int = 5) -> list[dict]` (run_id, params, métricas principais)
  - `get_model_version(name: str = "topic-classifier", alias: str = "champion") -> dict`
  - `get_gateway_config() -> dict`
  - `set_gateway_config(mode: str | None = None, canary_weight: int | None = None, active: str | None = None) -> dict` — valida antes de chamar o PUT; erro do gateway vira mensagem de erro da tool (não exceção não tratada).
  - Open WebUI: conexão MCP pré-configurada apontando para `http://mcp:8765/mcp` (se a versão pinada não suportar MCP nativo, usar `mcpo` como proxy OpenAPI e documentar).

- [ ] **Step 1: Testes** (cliente in-memory do FastMCP; gateway mockado)

```python
async def test_lists_six_tools(mcp_client): assert {t.name for t in await mcp_client.list_tools()} == {"ask","search_docs","list_runs","get_model_version","get_gateway_config","set_gateway_config"}
async def test_set_invalid_weight_returns_error(mcp_client):
    res = await mcp_client.call_tool("set_gateway_config", {"canary_weight": 150}, raise_on_error=False)
    assert res.is_error
```

- [ ] **Step 2–4:** FAIL → implementar → PASS
- [ ] **Step 5: Verificação manual:** no Open WebUI (`localhost:3000`), com modelo do provider + tools MCP ativas, o prompt "Coloque 50% de canary e me diga qual a versão champion do classificador" chama `set_gateway_config` e `get_model_version`; `GET /admin/config` mostra 50.
- [ ] **Step 6:** Commit `feat: MCP server exposing RAG, MLflow and gateway control`

---

### Task 13: CI/CD com GitHub Actions + CML

**Files:**
- Create: `.github/workflows/ci.yml`, `scripts/cml_report.py`
- Test: `tests/test_cml_report.py`

**Interfaces:**
- Consumes: `run_evaluation`, `reports/baseline_metrics.json`, `data/index/embeddings.parquet`
- Produces:
  - `cml_report.render(current: dict, baseline: dict) -> str` — tabela markdown PT-BR com métrica, baseline, PR, Δ e emoji (✅ melhora/igual, ⚠️ piora > 0.05); linha "Judge pulado (sem secret de API no fork)" quando `judge_skipped`.
  - Workflow em `pull_request`: job `test` (uv sync, ruff, `pytest -m "not integration"`) e job `eval` (serviço Qdrant container, `dvc pull -r public`, cache HF do BGE-M3 via `actions/cache`, indexa com embeddings pré-computados, `run_evaluation` para a variante alterada, `cml comment create` com o markdown). Secrets opcionais `OPENAI_API_KEY`/`GEMINI_API_KEY`.

- [ ] **Step 1: Testes**

```python
def test_regression_flagged(): assert "⚠️" in render({"hit_at_k": .6}, {"hit_at_k": .8})
def test_judge_skipped_line(): assert "Judge pulado" in render({"hit_at_k": .8, "judge_skipped": True}, {"hit_at_k": .8})
```

- [ ] **Step 2–4:** FAIL → implementar → PASS; `actionlint` (se disponível) sem erros.
- [ ] **Step 5:** Commit `ci: PR evaluation with CML report`

---

### Task 14: Bônus Kubernetes (kind)

**Files:**
- Create: `k8s/{kind-config.yaml,namespace.yaml,qdrant.yaml,rag-v1.yaml,rag-v2.yaml,ingress-canary.yaml,secret.example.yaml}`, alvos `k8s-up`, `k8s-canary WEIGHT=`, `k8s-down` no `Makefile`

**Interfaces:**
- Consumes: imagem `docker/app.Dockerfile` (carregada com `kind load docker-image`)
- Produces: cluster kind com ingress-nginx; `rag-v1` e `rag-v2` como Deployments+Services; Ingress principal → v1 e Ingress com `nginx.ingress.kubernetes.io/canary: "true"` + `canary-weight` → v2. Chave de API via Secret criado de `.env`.

- [ ] **Step 1:** `kubectl apply --dry-run=client -f k8s/` sem erros (e `kubeconform` se disponível)
- [ ] **Step 2:** Verificação manual: `make k8s-up && make k8s-canary WEIGHT=30`; 50 requisições → ~30% com header de v2
- [ ] **Step 3:** Commit `feat: kind bonus with nginx canary`

---

### Task 15: Documentação da aula

**Files:**
- Create: `README.md` (reescrever), `ROTEIRO-MONITOR.md`, `docs/etapas/00-setup.md` … `11-mcp.md`, `docs/etapas/bonus-kubernetes.md`, `docs/arquitetura.md` (diagrama Mermaid)
- Modify: `Makefile` — cada `etapa-NN` imprime "📖 docs/etapas/NN-*.md" ao final

**Conteúdo:**
- `README.md`: o que é, arquitetura (Mermaid), pré-requisitos, **setup antes da aula** (`cp .env.example .env`, `make setup`, `make doctor`), modo 4090 vs notebook, tabela das etapas, troubleshooting (porta ocupada, chave inválida, sem GPU, `dvc pull` falhou).
- Cada `docs/etapas/NN-*.md` no mesmo template: **Tema(s) do grupo** · **Conceito em 3 parágrafos** · **Comando** (`make etapa-NN`) · **O que observar** (URLs/saídas esperadas) · **Onde está no código** (paths clicáveis) · **Pergunta para pensar** · **Para ir além**.
- `ROTEIRO-MONITOR.md`: tabela de tempos da spec, por etapa: fala-chave (2–3 frases), comando, o que mostrar na tela, plano B (ex.: API caiu → `LLM_PROVIDER=gemini`; sem GPU → assistir), checkpoints de tempo (ex.: "se passou de 40 min no fim da etapa 05, pular a demo de shadow").

- [ ] **Step 1:** Escrever docs; todos os paths citados existem (`uv run python scripts/check_docs_links.py` — script simples que extrai paths em crases e verifica existência).
- [ ] **Step 2:** Ensaio: executar `make etapa-00` … `make etapa-11` em sequência numa máquina com 4090 e numa sem GPU; cronometrar; ajustar o roteiro se passar de 80 min.
- [ ] **Step 3:** Commit `docs: class walkthrough, per-step guides and monitor script`

---

## Dependências entre tasks

```
1 → 2 → 3 → 4 ─┐
1 → 5 ─────────┼→ 6 → 7 → 8
               │        └→ 9 → 10
7,8,9 → 11 → 12 → 13 → 14 → 15
```
Paralelizáveis: {2, 5} após 1; {3} após 2; {9} só depende do contrato HTTP do 7 (pode começar junto do 7).
