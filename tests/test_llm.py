import pytest

from llmops_recap.config import Settings
from llmops_recap.llm import LLMError, chat, get_client

MSGS = [{"role": "user", "content": "oi"}]


def test_gemini_client_uses_openai_compatible_base_url():
    c = get_client(Settings(llm_provider="gemini", gemini_api_key="k"))
    assert str(c.base_url).startswith("https://generativelanguage.googleapis.com/v1beta/openai")


def test_vllm_client_uses_configured_base_url_and_empty_key():
    c = get_client(Settings(llm_provider="vllm", vllm_base_url="http://gpu-box:8001/v1"))
    assert str(c.base_url).startswith("http://gpu-box:8001/v1")
    assert c.api_key == "EMPTY"


def test_missing_key_raises_llm_error():
    with pytest.raises(LLMError, match="openai") as exc:
        get_client(Settings(llm_provider="openai", openai_api_key=None))
    assert exc.value.provider == "openai"
    assert "LLM_PROVIDER" in str(exc.value)


def test_missing_gemini_key_raises_llm_error():
    with pytest.raises(LLMError, match="gemini"):
        get_client(Settings(llm_provider="gemini", gemini_api_key=None))


def test_chat_wraps_connection_error(fake_client_raising_connection_error):
    with pytest.raises(LLMError, match="LLM_PROVIDER") as exc:
        chat(MSGS, Settings(llm_provider="vllm"), client=fake_client_raising_connection_error)
    assert exc.value.provider == "vllm"
    assert "Falha no provider 'vllm'" in str(exc.value)


@pytest.mark.parametrize("status", [401, 429])
def test_chat_wraps_auth_and_rate_limit_errors(fake_client_with_status, status):
    s = Settings(llm_provider="openai", openai_api_key="bad")
    with pytest.raises(LLMError, match="Falha no provider 'openai'") as exc:
        chat(MSGS, s, client=fake_client_with_status(status))
    assert exc.value.provider == "openai"


def test_chat_returns_content(fake_client_returning):
    s = Settings(llm_provider="vllm")
    assert chat(MSGS, s, client=fake_client_returning("olá!")) == "olá!"
