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


@pytest.fixture
def tmp_mlflow(tmp_path, monkeypatch):
    """Point MLflow (tracking, registry, artifacts) at a throwaway SQLite store in `tmp_path`.

    `Settings.mlflow_tracking_uri` reads `MLFLOW_TRACKING_URI`, so the code under test
    picks this up; chdir keeps the default artifact root (`./mlruns`) inside `tmp_path`.
    """
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    import mlflow

    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("MLFLOW_REGISTRY_URI", uri)
    # Never wait on a network server: no retries, short timeout.
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_TIMEOUT", "5")
    monkeypatch.setenv("MLFLOW_DISABLE_AGENT_HINT", "1")
    monkeypatch.chdir(tmp_path)
    yield uri
    # The code under test sets MLflow's process-global URIs; don't leak them.
    mlflow.set_tracking_uri(None)
    mlflow.set_registry_uri(None)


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
