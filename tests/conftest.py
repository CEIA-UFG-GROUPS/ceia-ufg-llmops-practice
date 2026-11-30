import httpx2
import openai
import pytest

from llmops_recap.config import Settings


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch):
    """Keep tests independent from the developer's `.env` and shell environment."""
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)


def _fake_client(handler) -> openai.OpenAI:
    """OpenAI client whose HTTP layer is a MockTransport (no network)."""
    return openai.OpenAI(
        api_key="test",
        base_url="http://fake-llm.local/v1",
        max_retries=0,
        http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
    )


@pytest.fixture
def fake_client_raising_connection_error() -> openai.OpenAI:
    def handler(request):
        raise httpx2.ConnectError("connection refused", request=request)

    return _fake_client(handler)


@pytest.fixture
def fake_client_with_status():
    def make(status: int, message: str = "error") -> openai.OpenAI:
        def handler(request):
            return httpx2.Response(status, json={"error": {"message": message}})

        return _fake_client(handler)

    return make


@pytest.fixture
def fake_client_returning():
    def make(content: str) -> openai.OpenAI:
        def handler(request):
            return httpx2.Response(
                200,
                json={
                    "id": "chatcmpl-test",
                    "object": "chat.completion",
                    "created": 0,
                    "model": "fake-model",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": content},
                            "finish_reason": "stop",
                        }
                    ],
                },
            )

        return _fake_client(handler)

    return make
