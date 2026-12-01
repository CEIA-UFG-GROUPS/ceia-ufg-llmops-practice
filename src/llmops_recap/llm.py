"""Provider-agnostic chat client built on the OpenAI SDK.

OpenAI, Gemini (OpenAI-compatible endpoint) and vLLM all speak the same
chat-completions API, so a single `openai.OpenAI` client covers the three.
"""

import openai

from llmops_recap.config import Settings

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


class LLMError(Exception):
    """User-facing LLM failure; the message is in PT-BR and names the provider."""

    def __init__(self, provider: str, reason: str) -> None:
        self.provider = provider
        self.reason = reason
        super().__init__(
            f"Falha no provider '{provider}': {reason}. "
            "Verifique a chave ou troque LLM_PROVIDER no .env."
        )


def get_client(settings: Settings) -> openai.OpenAI:
    """Build an OpenAI SDK client for the configured provider."""
    provider = settings.llm_provider
    if provider == "openai":
        if not settings.openai_api_key:
            raise LLMError(provider, "OPENAI_API_KEY não definida")
        return openai.OpenAI(api_key=settings.openai_api_key)
    if provider == "gemini":
        if not settings.gemini_api_key:
            raise LLMError(provider, "GEMINI_API_KEY não definida")
        return openai.OpenAI(api_key=settings.gemini_api_key, base_url=GEMINI_BASE_URL)
    if provider == "vllm":
        # vLLM does not check the key, but the SDK requires a non-empty value.
        return openai.OpenAI(api_key="EMPTY", base_url=settings.vllm_base_url)
    raise LLMError(provider, "provider desconhecido")


def chat(
    messages: list[dict],
    settings: Settings,
    *,
    client: openai.OpenAI | None = None,
    model: str | None = None,
    temperature: float = 0.0,
) -> str:
    """Run a chat completion and return the assistant's text.

    Auth, quota and connection failures are converted into `LLMError`.
    """
    provider = settings.llm_provider
    client = client or get_client(settings)
    try:
        response = client.chat.completions.create(
            model=model or settings.resolved_model,
            messages=messages,
            temperature=temperature,
        )
    except openai.AuthenticationError as exc:
        raise LLMError(provider, "chave de API inválida ou não autorizada") from exc
    except openai.RateLimitError as exc:
        raise LLMError(provider, "limite de requisições ou cota esgotada") from exc
    except openai.APIConnectionError as exc:
        raise LLMError(provider, "não foi possível conectar ao servidor do modelo") from exc
    return response.choices[0].message.content or ""
