"""Pre-class environment check (`make doctor`).

Run it days before the class, after `make setup`. Every check prints ✅ (ok),
❌ (critical: the class will not work until it is fixed) or ⚠️ (warning), with a hint
in PT-BR. The exit code is 1 when any critical check fails.

Checks: Docker and Compose v2 usable without sudo; the class ports are free (or
already used by this stack); `.env` exists; the LLM provider key works
(`client.models.list()` with a short timeout; the key itself is never printed);
`LLM_PROVIDER=vllm` (the `.env.example` default) needs no key: with a GPU it is only a
warning until `make up-gpu` starts vLLM, without a GPU it is critical (switch to
openai/gemini and `make up`); NVIDIA GPU -> `make up-gpu`, otherwise `make up` with a
cloud provider; DVC data present; BGE-M3 in the Hugging Face cache; free disk space.

`run_checks(settings)` returns the list of `Check`s; the system probes
(`has_nvidia_gpu`, `verify_key`, `stack_ports`, ...) are module-level functions so
tests can monkeypatch them.
"""

import json
import os
import shutil
import socket
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from llmops_recap.config import Settings
from llmops_recap.llm import LLMError, get_client

KEY_TIMEOUT_S = 8.0
MIN_FREE_GB = 30
# Host ports of the stack (Global Constraints). vLLM (8001) is only checked with a GPU.
PORTS: dict[str, int] = {
    "gateway": 8000,
    "rag-v1": 8101,
    "rag-v2": 8102,
    "MLflow": 5000,
    "Prefect": 4200,
    "Qdrant": 6333,
    "MinIO": 9000,
    "MinIO console": 9001,
    "MCP": 8765,
    "Open WebUI": 3000,
}
VLLM_PORT = 8001
DVC_FILES = (
    "data/corpus/raw/v1",
    "data/corpus/raw/v2",
    "data/index/embeddings.parquet",
    "data/golden/golden_set.jsonl",
    "data/golden/topic_train.jsonl",
)
KEY_ENV = {"openai": "OPENAI_API_KEY", "gemini": "GEMINI_API_KEY"}


@dataclass
class Check:
    name: str
    ok: bool
    hint: str = ""
    critical: bool = True


# --------------------------------------------------------------------------- probes


def _run(cmd: list[str], timeout: float = 20.0) -> tuple[int, str]:
    """(exit code, stdout+stderr); 127 when the program does not exist, 124 on timeout."""
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, encoding="utf-8", errors="replace"
        )
    except FileNotFoundError:
        return 127, ""
    except subprocess.TimeoutExpired:
        return 124, ""
    return proc.returncode, (proc.stdout or "") + (proc.stderr or "")


def has_nvidia_gpu() -> bool:
    if shutil.which("nvidia-smi") is None:
        return False
    code, out = _run(["nvidia-smi", "-L"], timeout=15)
    return code == 0 and "GPU" in out


def port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def stack_ports() -> set[int]:
    """Host ports published by this compose project (empty if Docker is unavailable)."""
    code, out = _run(["docker", "compose", "ps", "--format", "json"])
    if code != 0:
        return set()
    out = out.strip()
    try:
        data = (
            json.loads(out)
            if out.startswith("[")
            else [json.loads(line) for line in out.splitlines() if line.strip().startswith("{")]
        )
    except json.JSONDecodeError:
        return set()
    return {
        int(pub["PublishedPort"])
        for container in data
        for pub in container.get("Publishers") or []
        if pub.get("PublishedPort")
    }


def verify_key(settings: Settings) -> str | None:
    """None if the provider answers `models.list()`; otherwise a PT-BR reason.

    The reason never contains the key (only the exception type is used).
    """
    import openai

    try:
        client = get_client(settings).with_options(timeout=KEY_TIMEOUT_S, max_retries=0)
        client.models.list()
    except LLMError as exc:
        return exc.reason
    except openai.AuthenticationError:
        return "chave inválida ou não autorizada"
    except openai.PermissionDeniedError:
        return "chave sem permissão para listar modelos"
    except openai.RateLimitError:
        return "limite de requisições ou cota esgotada"
    except openai.APITimeoutError:
        return f"o provider não respondeu em {KEY_TIMEOUT_S:.0f} s"
    except openai.APIConnectionError:
        return "não foi possível conectar (rede/proxy?)"
    except openai.APIError as exc:
        return f"erro do provider ({type(exc).__name__})"
    return None


def hf_cache_dir() -> Path:
    if os.environ.get("HF_CACHE_DIR"):
        return Path(os.environ["HF_CACHE_DIR"]).expanduser()
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]).expanduser()
    return Path("~/.cache/huggingface").expanduser()


def free_disk_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / 1e9


# --------------------------------------------------------------------------- checks


def check_docker() -> Check:
    code, out = _run(["docker", "version", "--format", "{{.Server.Version}}"])
    if code == 0:
        return Check("Docker acessível sem sudo", True, f"Docker Engine {out.strip()}")
    if code == 127:
        hint = "Docker não encontrado: instale o Docker Engine (ou Docker Desktop)."
    elif "permission denied" in out.lower():
        hint = (
            "Seu usuário não acessa o Docker sem sudo. Peça ao administrador para incluí-lo "
            "no grupo `docker` (depois saia e entre de novo) ou use o Docker rootless."
        )
    else:
        hint = "O daemon do Docker não respondeu: inicie o Docker (Docker Desktop ou serviço)."
    return Check("Docker acessível sem sudo", False, hint)


def check_compose() -> Check:
    code, out = _run(["docker", "compose", "version", "--short"])
    version = out.strip().lstrip("v")
    major = version.split(".", 1)[0]
    if code == 0 and major.isdigit() and int(major) >= 2:
        return Check("Docker Compose v2", True, f"versão {version}")
    return Check(
        "Docker Compose v2",
        False,
        "`docker compose` (v2) não encontrado: instale o plugin docker-compose-plugin "
        "(o antigo `docker-compose` v1 não serve).",
    )


def check_ports(gpu: bool) -> Check:
    ports = dict(PORTS)
    if gpu:
        ports["vLLM"] = VLLM_PORT
    busy = {name: port for name, port in ports.items() if port_in_use(port)}
    if busy:
        ours = stack_ports()
        busy = {name: port for name, port in busy.items() if port not in ours}
    if not busy:
        return Check("Portas da aula livres", True, "ou já usadas pela própria stack")
    ordered = sorted(busy.items(), key=lambda item: item[1])
    listing = ", ".join(f"{port} ({name})" for name, port in ordered)
    return Check(
        "Portas da aula livres",
        False,
        f"Ocupadas por outro processo: {listing}. Feche o programa que as usa "
        "(descubra com `ss -ltnp` ou `lsof -i :PORTA`).",
    )


def check_env_file(env_path: Path) -> Check:
    if env_path.is_file():
        return Check("Arquivo .env", True, str(env_path))
    return Check(
        "Arquivo .env",
        False,
        "Não existe: rode `cp .env.example .env` (padrão LLM_PROVIDER=vllm, para GPU; "
        "sem GPU, troque para openai ou gemini e preencha a chave).",
    )


def check_llm(settings: Settings, gpu: bool) -> Check:
    provider = settings.llm_provider
    name = f"LLM provider '{provider}'"
    if provider == "vllm":
        if not gpu:
            return Check(
                name,
                False,
                "LLM_PROVIDER=vllm (padrão do .env.example) precisa de GPU NVIDIA e nenhuma "
                "foi encontrada. Sem GPU, troque LLM_PROVIDER para openai ou gemini no .env, "
                "preencha a chave (OPENAI_API_KEY ou GEMINI_API_KEY) e suba com `make up`.",
            )
        reason = verify_key(settings)
        if reason is None:
            return Check(name, True, f"vLLM respondendo em {settings.vllm_base_url}")
        return Check(
            name,
            False,
            f"vLLM em {settings.vllm_base_url}: {reason}. Normal antes da aula: ele só "
            "existe depois de `make up-gpu` (o primeiro start baixa ~5,5 GB); rode "
            "`make doctor` de novo depois disso. Nenhuma chave é necessária para o vLLM.",
            critical=False,
        )
    env_var = KEY_ENV[provider]
    if not (settings.openai_api_key if provider == "openai" else settings.gemini_api_key):
        return Check(
            name,
            False,
            f"{env_var} está vazia no .env. Preencha-a ou troque LLM_PROVIDER "
            "(openai | gemini | vllm com GPU).",
        )
    reason = verify_key(settings)
    if reason is None:
        return Check(name, True, f"{env_var} válida (modelo {settings.resolved_model})")
    return Check(
        name,
        False,
        f"{env_var}: {reason}. Corrija a chave ou troque LLM_PROVIDER no .env.",
    )


def check_gpu(gpu: bool) -> Check:
    if gpu:
        return Check(
            "GPU NVIDIA",
            True,
            "detectada: suba com `make up-gpu` (vLLM + embeddings em CUDA).",
            critical=False,
        )
    return Check(
        "GPU NVIDIA",
        True,
        "não encontrada: suba com `make up` (embeddings em CPU) e use LLM_PROVIDER openai "
        "ou gemini. Na etapa 07 (vLLM), assista o monitor.",
        critical=False,
    )


def check_dvc_data(root: Path) -> Check:
    missing = [p for p in DVC_FILES if not (root / p).exists()]
    if not missing:
        return Check("Dados do DVC", True, "corpus, embeddings e golden set presentes")
    return Check(
        "Dados do DVC",
        False,
        f"Faltando: {', '.join(missing)}. Rode `make setup` (faz `dvc pull -r public`).",
    )


def check_hf_cache() -> Check:
    cache = hf_cache_dir()
    snapshots = cache / "hub" / "models--BAAI--bge-m3" / "snapshots"
    if snapshots.is_dir() and any(snapshots.iterdir()):
        return Check("BGE-M3 no cache do Hugging Face", True, str(cache), critical=False)
    return Check(
        "BGE-M3 no cache do Hugging Face",
        False,
        f"Não encontrado em {cache}. `make setup` baixa (~2,3 GB); sem isso a primeira "
        "pergunta ao RAG baixa o modelo dentro do container.",
        critical=False,
    )


def check_disk(root: Path) -> Check:
    free = free_disk_gb(root)
    if free >= MIN_FREE_GB:
        return Check("Espaço em disco", True, f"{free:.0f} GB livres", critical=False)
    return Check(
        "Espaço em disco",
        False,
        f"Só {free:.0f} GB livres (recomendado ≥ {MIN_FREE_GB} GB para imagens, modelos e "
        "volumes). Libere espaço (`docker system prune` remove imagens antigas).",
        critical=False,
    )


def run_checks(
    settings: Settings, *, env_path: Path = Path(".env"), root: Path = Path(".")
) -> list[Check]:
    gpu = has_nvidia_gpu()
    return [
        check_docker(),
        check_compose(),
        check_ports(gpu),
        check_env_file(env_path),
        check_llm(settings, gpu),
        check_gpu(gpu),
        check_dvc_data(root),
        check_hf_cache(),
        check_disk(root),
    ]


# --------------------------------------------------------------------------- CLI


def _color(text: str, code: str) -> str:
    if os.environ.get("NO_COLOR") or not sys.stdout.isatty():
        return text
    return f"\033[{code}m{text}\033[0m"


def render(check: Check) -> str:
    if check.ok:
        mark, color = "✅", "32"
    elif check.critical:
        mark, color = "❌", "31"
    else:
        mark, color = "⚠️ ", "33"
    line = f"{mark} {_color(check.name, color)}"
    return f"{line}\n   {check.hint}" if check.hint else line


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    print("Verificando o ambiente da aula...\n")
    checks = run_checks(Settings())
    for check in checks:
        print(render(check))
    failed = [c for c in checks if not c.ok and c.critical]
    warnings = [c for c in checks if not c.ok and not c.critical]
    print()
    if failed:
        print(_color(f"{len(failed)} problema(s) crítico(s): corrija antes da aula.", "31"))
        return 1
    suffix = f" ({len(warnings)} aviso(s))" if warnings else ""
    print(_color(f"Tudo pronto para a aula{suffix}.", "32"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
