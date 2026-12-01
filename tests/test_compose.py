"""Static checks of the compose files (no Docker needed)."""

import json
import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
COMPOSE = ROOT / "compose.yaml"
COMPOSE_GPU = ROOT / "compose.gpu.yaml"

# Global Constraints: host port of each service in the core stack.
EXPECTED_PORTS = {
    "gateway": {8000},
    "rag-v1": {8101},
    "rag-v2": {8102},
    "mlflow": {5000},
    "prefect": {4200},
    "qdrant": {6333},
    "minio": {9000, 9001},
    "mcp": {8765},
    "open-webui": {3000},
}


@pytest.fixture(scope="module")
def compose() -> dict:
    return yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def compose_gpu() -> dict:
    return yaml.safe_load(COMPOSE_GPU.read_text(encoding="utf-8"))


def host_ports(service: dict) -> set[int]:
    ports = set()
    for entry in service.get("ports", []):
        published = entry["published"] if isinstance(entry, dict) else str(entry).split(":")[0]
        ports.add(int(published))
    return ports


def assert_pinned(image: str) -> None:
    name, sep, tag = image.rpartition(":")
    assert sep and "/" not in tag, f"image without tag: {image}"
    assert tag != "latest", f"image on :latest: {image}"
    assert not tag.startswith("$"), f"image tag from a variable: {image}"
    assert re.search(r"\d", tag), f"tag is not a version: {image}"


def test_core_stack_never_mentions_gpu(compose):
    # The parsed config (comments dropped), like `docker compose config`.
    text = yaml.safe_dump(compose).lower()
    assert "nvidia" not in text
    assert "gpu" not in text
    assert "cuda" not in text


def test_every_image_is_pinned(compose, compose_gpu):
    for doc in (compose, compose_gpu):
        for name, service in doc["services"].items():
            if "image" in service:
                assert_pinned(service["image"])
            else:
                assert "build" in service or name in compose["services"], name


def test_core_services_present(compose):
    expected = {"qdrant", "mlflow", "prefect", "minio", "rag-v1", "rag-v2", "gateway", "mcp"}
    assert expected | {"open-webui", "bootstrap"} <= set(compose["services"])


def test_host_ports_match_global_constraints(compose):
    services = compose["services"]
    for name, ports in EXPECTED_PORTS.items():
        assert host_ports(services[name]) == ports, name
    published = [p for s in services.values() for p in host_ports(s)]
    assert len(published) == len(set(published)), "two services publish the same port"


def test_dependencies_wait_for_health(compose):
    services = compose["services"]
    for name in ("rag-v1", "rag-v2", "gateway", "mcp", "open-webui", "bootstrap"):
        for dep, cond in services[name]["depends_on"].items():
            assert cond["condition"] == "service_healthy", (name, dep)
            assert "healthcheck" in services[dep], dep


def test_gateway_targets_both_variants_and_writes_runtime(compose):
    gateway = compose["services"]["gateway"]
    env = gateway["environment"]
    assert env["RAG_V1_URL"] == "http://rag-v1:8101"
    assert env["RAG_V2_URL"] == "http://rag-v2:8102"
    assert any(str(v).startswith("./runtime:") for v in gateway["volumes"])


def test_open_webui_uses_the_gateway(compose):
    env = compose["services"]["open-webui"]["environment"]
    assert env["OPENAI_API_BASE_URLS"].split(";")[0] == "http://gateway:8000/v1"
    assert len(env["OPENAI_API_BASE_URLS"].split(";")) == len(env["OPENAI_API_KEYS"].split(";"))
    assert env["WEBUI_AUTH"] == "False"


def test_mcp_service(compose):
    mcp = compose["services"]["mcp"]
    assert mcp["command"] == ["python", "-m", "llmops_recap.mcp_server.server"]
    assert mcp["image"] == compose["services"]["gateway"]["image"]
    assert mcp["environment"]["PORT"] == "8765"
    assert mcp["environment"]["GATEWAY_URL"] == "http://gateway:8000"
    assert {"gateway", "qdrant", "mlflow"} <= set(mcp["depends_on"])
    # Shared app healthcheck: GET http://127.0.0.1:$PORT/health.
    assert "/health" in mcp["healthcheck"]["test"][-1]


def test_open_webui_connects_to_the_mcp_server(compose):
    webui = compose["services"]["open-webui"]
    connections = json.loads(webui["environment"]["TOOL_SERVER_CONNECTIONS"])
    assert len(connections) == 1
    conn = connections[0]
    assert conn["type"] == "mcp"
    assert conn["url"] == "http://mcp:8765/mcp"
    assert conn["config"]["enable"] is True
    assert conn["info"]["id"]
    assert webui["depends_on"]["mcp"]["condition"] == "service_healthy"


def test_embedder_services_run_offline_with_room_to_load_the_model(compose):
    services = compose["services"]
    for name in ("rag-v1", "rag-v2", "mcp"):
        assert services[name]["environment"]["HF_HUB_OFFLINE"] == "1", name
        start = services[name]["healthcheck"]["start_period"]
        assert start.endswith("s") and int(start[:-1]) >= 120, (name, start)
    assert "HF_HUB_OFFLINE" not in services["gateway"]["environment"]


def test_gpu_override(compose_gpu):
    services = compose_gpu["services"]
    vllm = services["vllm"]
    assert host_ports(vllm) == {8001}
    for flag in ("--enable-auto-tool-choice", "--tool-call-parser=hermes", "--max-model-len=8192"):
        assert flag in vllm["command"]
    for name in ("rag-v1", "rag-v2"):
        assert services[name]["environment"]["EMBEDDING_DEVICE"] == "cuda"
        devices = services[name]["deploy"]["resources"]["reservations"]["devices"]
        assert devices[0]["driver"] == "nvidia"
        assert services[name]["environment"]["VLLM_BASE_URL"] == "http://vllm:8000/v1"
