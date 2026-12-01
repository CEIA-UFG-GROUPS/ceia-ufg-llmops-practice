"""Application settings, loaded from environment variables and `.env`."""

from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

Provider = Literal["openai", "gemini", "vllm"]

DEFAULT_MODELS: dict[str, str] = {
    "openai": "gpt-4.1-mini",
    "gemini": "gemini-2.5-flash",
    "vllm": "Qwen/Qwen2.5-7B-Instruct-AWQ",
}


class Settings(BaseSettings):
    # Empty values in `.env` (e.g. `LLM_MODEL=`) fall back to the defaults below.
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", env_ignore_empty=True, extra="ignore"
    )

    llm_provider: Provider = "openai"
    openai_api_key: str | None = None
    gemini_api_key: str | None = None
    vllm_base_url: str = "http://localhost:8001/v1"
    llm_model: str | None = None
    judge_model: str | None = None

    embedding_model: str = "BAAI/bge-m3"
    embedding_device: Literal["auto", "cpu", "cuda"] = "auto"

    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "mlops_docs"
    mlflow_tracking_uri: str = "http://localhost:5000"

    rag_variant: Literal["v1", "v2"] = "v1"
    gateway_log_path: str = "runtime/logs/requests.jsonl"

    @property
    def resolved_model(self) -> str:
        """Explicit `llm_model`, or the provider's default model."""
        return self.llm_model or DEFAULT_MODELS[self.llm_provider]
