from llmops_recap.config import Settings
from llmops_recap.topics import TOPICS


def test_resolved_model_defaults():
    assert Settings(llm_provider="openai", openai_api_key="x").resolved_model == "gpt-4.1-mini"
    assert Settings(llm_provider="gemini", gemini_api_key="x").resolved_model == "gemini-2.5-flash"
    assert Settings(llm_provider="vllm").resolved_model == "Qwen/Qwen2.5-7B-Instruct-AWQ"


def test_explicit_llm_model_overrides_default():
    assert Settings(llm_provider="gemini", llm_model="gemini-2.5-pro").resolved_model == (
        "gemini-2.5-pro"
    )


def test_settings_defaults():
    s = Settings()
    assert s.llm_provider == "openai"
    assert s.vllm_base_url == "http://localhost:8001/v1"
    assert s.embedding_model == "BAAI/bge-m3"
    assert s.embedding_device == "auto"
    assert s.qdrant_url == "http://localhost:6333"
    assert s.qdrant_collection == "mlops_docs"
    assert s.mlflow_tracking_uri == "http://localhost:5000"
    assert s.rag_variant == "v1"
    assert s.gateway_log_path == "runtime/logs/requests.jsonl"
    assert s.judge_model is None


def test_settings_read_from_env(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "vllm")
    monkeypatch.setenv("RAG_VARIANT", "v2")
    s = Settings()
    assert s.llm_provider == "vllm" and s.rag_variant == "v2"


def test_topics_has_13_unique():
    assert len(set(TOPICS)) == 13


def test_topics_order():
    assert TOPICS == (
        "kubernetes",
        "mcp",
        "data-validation",
        "experiment-tracking",
        "dvc",
        "pipelines",
        "feature-store",
        "model-registry",
        "cicd",
        "serving",
        "deploy-strategies",
        "monitoring",
        "explainability",
    )


def test_empty_env_values_fall_back_to_defaults(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("LLM_MODEL", "")
    s = Settings()
    assert s.openai_api_key is None
    assert s.resolved_model == "gpt-4.1-mini"
