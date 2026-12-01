"""Static checks of the Kubernetes bonus manifests in k8s/ (no cluster needed)."""

import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
K8S = ROOT / "k8s"
NAMESPACE = "llmops-recap"
CLUSTER_SCOPED = {"Namespace", "Cluster"}
CANARY = "nginx.ingress.kubernetes.io/canary"
CANARY_WEIGHT = "nginx.ingress.kubernetes.io/canary-weight"


def load_docs(path: Path) -> list[dict]:
    return [doc for doc in yaml.safe_load_all(path.read_text(encoding="utf-8")) if doc]


MANIFESTS = sorted(K8S.glob("*.yaml"))
ALL_DOCS = [(path.name, doc) for path in MANIFESTS for doc in load_docs(path)]


def by_kind(kind: str) -> list[dict]:
    return [doc for _, doc in ALL_DOCS if doc["kind"] == kind]


def find(kind: str, name: str) -> dict:
    matches = [doc for doc in by_kind(kind) if doc["metadata"].get("name") == name]
    assert len(matches) == 1, f"expected one {kind}/{name}, got {len(matches)}"
    return matches[0]


def kind_cluster() -> dict:
    # kind's Cluster config has a top-level `name`, not Kubernetes `metadata`.
    (cluster,) = by_kind("Cluster")
    assert cluster["name"] == "llmops-recap"
    return cluster


def pod_spec(doc: dict) -> dict:
    return doc["spec"]["template"]["spec"]


def containers(doc: dict) -> list[dict]:
    spec = pod_spec(doc)
    return spec.get("initContainers", []) + spec["containers"]


def assert_pinned(image: str) -> None:
    name = image.split("@", 1)[0]
    _, sep, tag = name.rpartition(":")
    assert sep and "/" not in tag, f"image without tag: {image}"
    assert tag != "latest", f"image on :latest: {image}"
    assert re.search(r"\d", tag), f"tag is not a version: {image}"


def test_expected_files_exist():
    expected = {
        "kind-config.yaml",
        "namespace.yaml",
        "qdrant.yaml",
        "rag-v1.yaml",
        "rag-v2.yaml",
        "ingress-canary.yaml",
        "secret.example.yaml",
        "index-v1.yaml",
    }
    assert expected <= {p.name for p in MANIFESTS}


@pytest.mark.parametrize("path", MANIFESTS, ids=lambda p: p.name)
def test_every_document_parses_with_kind_and_api_version(path):
    docs = load_docs(path)
    assert docs, f"{path.name} is empty"
    for doc in docs:
        assert doc.get("apiVersion") and doc.get("kind"), path.name


def test_namespace_is_consistent():
    assert find("Namespace", NAMESPACE)
    for filename, doc in ALL_DOCS:
        if doc["kind"] in CLUSTER_SCOPED:
            continue
        assert doc["metadata"].get("namespace") == NAMESPACE, (filename, doc["kind"])


def test_every_image_has_an_exact_tag():
    workloads = by_kind("Deployment") + by_kind("Job")
    assert workloads
    for doc in workloads:
        for container in containers(doc):
            assert_pinned(container["image"])
    for node in kind_cluster()["nodes"]:
        assert_pinned(node["image"])


def test_images_match_compose():
    compose = yaml.safe_load((ROOT / "compose.yaml").read_text(encoding="utf-8"))
    qdrant_image = compose["services"]["qdrant"]["image"]
    app_image = compose["services"]["rag-v1"]["image"]
    assert pod_spec(find("Deployment", "qdrant"))["containers"][0]["image"] == qdrant_image
    for name in ("rag-v1", "rag-v2"):
        container = pod_spec(find("Deployment", name))["containers"][0]
        assert container["image"] == app_image
        # Loaded with `kind load docker-image`: must never be pulled from a registry.
        assert container["imagePullPolicy"] == "IfNotPresent"
    assert pod_spec(find("Job", "index-v1"))["containers"][0]["image"] == app_image


@pytest.mark.parametrize(("variant", "port"), [("v1", 8101), ("v2", 8102)])
def test_rag_deployment(variant, port):
    deployment = find("Deployment", f"rag-{variant}")
    container = pod_spec(deployment)["containers"][0]
    assert container["command"] == ["python", "-m", "llmops_recap.rag.service"]
    env = {e["name"]: e.get("value") for e in container["env"]}
    assert env["RAG_VARIANT"] == variant
    assert env["PORT"] == str(port)
    assert env["QDRANT_URL"] == "http://qdrant:6333"
    assert env["HF_HUB_OFFLINE"] == "1"
    assert {"secretRef": {"name": "llm-keys"}} in container["envFrom"]
    assert container["ports"][0]["containerPort"] == port

    for probe in ("readinessProbe", "livenessProbe", "startupProbe"):
        assert container[probe]["httpGet"]["path"] == "/health", probe
    # Room for loading BGE-M3 on CPU before liveness can kill the pod.
    startup = container["startupProbe"]
    assert (
        startup["initialDelaySeconds"] + startup["periodSeconds"] * startup["failureThreshold"]
        >= 240
    )

    resources = container["resources"]
    assert resources["requests"]["memory"] and resources["limits"]["memory"]
    assert resources["requests"]["cpu"] and resources["limits"]["cpu"]

    service = find("Service", f"rag-{variant}")
    assert service["spec"]["selector"] == deployment["spec"]["selector"]["matchLabels"]


def test_qdrant_has_probes():
    container = pod_spec(find("Deployment", "qdrant"))["containers"][0]
    assert container["readinessProbe"] and container["livenessProbe"]


def test_ingress_canary_annotations():
    main = find("Ingress", "rag")
    canary = find("Ingress", "rag-canary")
    assert CANARY not in main["metadata"].get("annotations", {})
    annotations = canary["metadata"]["annotations"]
    assert annotations[CANARY] == "true"
    assert 0 <= int(annotations[CANARY_WEIGHT]) <= 100

    def backend(ingress: dict) -> str:
        return ingress["spec"]["rules"][0]["http"]["paths"][0]["backend"]["service"]["name"]

    assert backend(main) == "rag-v1"
    assert backend(canary) == "rag-v2"
    # ingress-nginx only pairs a canary with a main Ingress of the same host and path.
    assert main["spec"]["rules"][0].get("host") == canary["spec"]["rules"][0].get("host")
    assert main["spec"]["ingressClassName"] == canary["spec"]["ingressClassName"] == "nginx"


def test_secret_example_has_only_placeholders():
    secret = find("Secret", "llm-keys")
    assert "data" not in secret, "use stringData with placeholders, never encoded values"
    for key, value in secret["stringData"].items():
        if re.search(r"KEY|TOKEN|PASSWORD|SECRET", key):
            assert value == "" or re.fullmatch(r"<[^<>]+>", value), f"{key} looks real"


def test_kind_config():
    cluster = kind_cluster()
    (node,) = cluster["nodes"]
    assert node["labels"]["ingress-ready"] == "true"
    assert {"containerPort": 80, "hostPort": 8080} == {
        k: node["extraPortMappings"][0][k] for k in ("containerPort", "hostPort")
    }
    mounts = {m["containerPath"]: m["hostPath"] for m in node["extraMounts"]}
    # Template placeholders rendered by `make k8s-up`.
    assert mounts["/mnt/llmops/data/index"] == "__REPO_DIR__/data/index"
    assert mounts["/mnt/llmops/hf-cache"] == "__HF_CACHE_DIR__"


def test_hostpath_volumes_point_at_kind_mounts():
    node_paths = set()
    for node in kind_cluster()["nodes"]:
        node_paths |= {m["containerPath"] for m in node["extraMounts"]}
    for doc in by_kind("Deployment") + by_kind("Job"):
        for volume in pod_spec(doc).get("volumes", []):
            if "hostPath" in volume:
                assert volume["hostPath"]["path"] in node_paths, doc["metadata"]["name"]


def test_makefile_targets():
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    for target in ("k8s-up:", "k8s-canary:", "k8s-down:", "k8s-demo:"):
        assert f"\n{target}" in makefile
    assert "--from-env-file=.env" in makefile
    assert "controller-v1.15.1" in makefile
    assert "kind load docker-image" in makefile
