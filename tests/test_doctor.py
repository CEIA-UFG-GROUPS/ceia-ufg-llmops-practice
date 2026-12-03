import importlib.util
import socket
import sys
from pathlib import Path

import pytest

from llmops_recap.config import Settings

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("doctor", ROOT / "scripts" / "doctor.py")
doctor = importlib.util.module_from_spec(_spec)
sys.modules["doctor"] = doctor
_spec.loader.exec_module(doctor)
run_checks = doctor.run_checks
# Real implementations, kept before the autouse fixture stubs them.
REAL_VERIFY_KEY = doctor.verify_key
REAL_PORT_IN_USE = doctor.port_in_use

SECRET = "sk-test-SECRET-should-never-be-printed"


@pytest.fixture(autouse=True)
def no_system_probes(monkeypatch):
    """No subprocess, network or real ports: Docker ok, nothing listening, no GPU."""
    monkeypatch.setattr(doctor, "_run", lambda cmd, timeout=20.0: (0, "2.30.0"))
    monkeypatch.setattr(doctor, "has_nvidia_gpu", lambda: False)
    monkeypatch.setattr(doctor, "port_in_use", lambda port: False)
    monkeypatch.setattr(doctor, "stack_ports", lambda: set())
    monkeypatch.setattr(doctor, "verify_key", lambda settings: None)


def by_name(checks, prefix):
    return next(c for c in checks if c.name.startswith(prefix))


def test_vllm_without_gpu_is_critical(monkeypatch):
    monkeypatch.setattr(doctor, "has_nvidia_gpu", lambda: False)
    checks = run_checks(Settings(llm_provider="vllm"))
    assert any(not c.ok and "LLM_PROVIDER" in c.hint for c in checks)
    llm = by_name(checks, "LLM provider")
    assert llm.critical and not llm.ok


def test_vllm_with_gpu_suggests_up_gpu(monkeypatch):
    monkeypatch.setattr(doctor, "has_nvidia_gpu", lambda: True)
    monkeypatch.setattr(doctor, "verify_key", lambda settings: "conexão recusada")
    checks = run_checks(Settings(llm_provider="vllm"))
    assert "make up-gpu" in by_name(checks, "GPU").hint
    llm = by_name(checks, "LLM provider")
    assert not llm.ok and not llm.critical  # vLLM only exists after `make up-gpu`


def test_vllm_needs_no_key(monkeypatch):
    """vLLM is local: no OPENAI/GEMINI key is required, with or without it running."""
    monkeypatch.setattr(doctor, "has_nvidia_gpu", lambda: True)
    settings = Settings(_env_file=ROOT / ".env.example")
    assert settings.llm_provider == "vllm"  # the class default (GPU path)
    assert settings.openai_api_key is None and settings.gemini_api_key is None

    llm = by_name(run_checks(settings), "LLM provider")
    assert llm.ok and "vLLM respondendo" in llm.hint

    monkeypatch.setattr(doctor, "verify_key", lambda s: "conexão recusada")
    llm = by_name(run_checks(settings), "LLM provider")
    assert not llm.ok and not llm.critical
    assert "API_KEY" not in llm.hint and "make up-gpu" in llm.hint


def test_env_example_without_gpu_points_to_the_cloud_path(monkeypatch):
    monkeypatch.setattr(doctor, "has_nvidia_gpu", lambda: False)
    llm = by_name(run_checks(Settings(_env_file=ROOT / ".env.example")), "LLM provider")
    assert llm.critical and not llm.ok
    assert "openai ou gemini" in llm.hint and "make up" in llm.hint


def test_missing_key_is_critical_and_skips_the_network(monkeypatch):
    def boom(settings):
        raise AssertionError("must not call the provider without a key")

    monkeypatch.setattr(doctor, "verify_key", boom)
    checks = run_checks(Settings(llm_provider="openai", openai_api_key=None))
    llm = by_name(checks, "LLM provider")
    assert not llm.ok and llm.critical
    assert "OPENAI_API_KEY" in llm.hint and "LLM_PROVIDER" in llm.hint


def test_invalid_key_fails_without_printing_it(monkeypatch, capsys):
    monkeypatch.setattr(doctor, "verify_key", lambda settings: "chave inválida ou não autorizada")
    settings = Settings(llm_provider="gemini", gemini_api_key=SECRET)
    checks = run_checks(settings)
    llm = by_name(checks, "LLM provider")
    assert not llm.ok and llm.critical and "GEMINI_API_KEY" in llm.hint
    rendered = "\n".join(doctor.render(c) for c in checks)
    assert SECRET not in rendered


def test_verify_key_hides_the_key(monkeypatch):
    """A real auth failure (mocked transport) reports the reason, never the key."""
    import httpx2

    def handler(request):
        msg = f"Incorrect API key provided: {SECRET}"
        return httpx2.Response(401, json={"error": {"message": msg}})

    real_get_client = doctor.get_client

    def fake_get_client(settings):
        return real_get_client(settings).with_options(
            base_url="http://fake-llm.local/v1",
            http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
        )

    monkeypatch.setattr(doctor, "get_client", fake_get_client)
    reason = REAL_VERIFY_KEY(Settings(llm_provider="openai", openai_api_key=SECRET))
    assert reason == "chave inválida ou não autorizada"
    assert SECRET not in reason


def test_valid_key_passes():
    checks = run_checks(Settings(llm_provider="openai", openai_api_key=SECRET))
    assert by_name(checks, "LLM provider").ok


def test_busy_port_is_reported(monkeypatch):
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen()
        port = server.getsockname()[1]
        monkeypatch.setattr(doctor, "PORTS", {"teste": port})
        monkeypatch.setattr(doctor, "port_in_use", REAL_PORT_IN_USE)
        check = by_name(run_checks(Settings()), "Portas")
        assert not check.ok and check.critical
        assert str(port) in check.hint and "teste" in check.hint

        # The same port published by our own stack is fine (`make doctor` after `make up`).
        monkeypatch.setattr(doctor, "stack_ports", lambda: {port})
        assert by_name(run_checks(Settings()), "Portas").ok


def test_missing_env_file(tmp_path):
    check = by_name(run_checks(Settings(), env_path=tmp_path / ".env"), "Arquivo .env")
    assert not check.ok and check.critical
    assert "cp .env.example .env" in check.hint


def test_env_file_present(tmp_path):
    env = tmp_path / ".env"
    env.write_text("LLM_PROVIDER=openai\n", encoding="utf-8")
    assert by_name(run_checks(Settings(), env_path=env), "Arquivo .env").ok


def test_missing_dvc_data_is_critical(tmp_path):
    check = by_name(run_checks(Settings(), root=tmp_path), "Dados do DVC")
    assert not check.ok and check.critical and "dvc pull" in check.hint


def test_docker_permission_denied_hint(monkeypatch):
    monkeypatch.setattr(
        doctor,
        "_run",
        lambda cmd, timeout=20.0: (1, "permission denied while trying to connect"),
    )
    check = by_name(run_checks(Settings()), "Docker acessível")
    assert not check.ok and "grupo `docker`" in check.hint


def test_main_exit_code(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)  # no .env, no data -> critical failures
    assert doctor.main() == 1
    assert "❌" in capsys.readouterr().out
