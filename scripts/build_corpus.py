"""Build the raw markdown corpus (v1 and v2) from official MLOps tool docs.

Every file is downloaded from raw.githubusercontent.com at a *pinned commit*, so
re-running this script always produces byte-identical files. Only repositories
whose documentation is licensed Apache-2.0, MIT or CC-BY-4.0 are used.

Output (versioned with DVC, not git):
    data/corpus/raw/{v1,v2}/<tool>/<file>.md(x)
    data/corpus/raw/{v1,v2}/manifest.json   {relative_path: topic}
    data/corpus/raw/{v1,v2}/sources.json    {relative_path: provenance + updated_at + lang}
And, versioned with git:
    data/corpus/raw/SOURCES.md              attribution and licenses

v1 covers 11 topics; v2 = v1 + `serving` and `feature-store` docs + updates
(a newer MCP spec version of the architecture page and an extra Prefect page).

Run once by the maintainers:
    uv run python scripts/build_corpus.py
Set GITHUB_TOKEN to avoid the anonymous GitHub API rate limit (60 requests/hour).
"""

import argparse
import json
import os
import shutil
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

RAW_URL = "https://raw.githubusercontent.com/{repo}/{sha}/{path}"
COMMITS_API = "https://api.github.com/repos/{repo}/commits?path={path}&sha={sha}&per_page=1"
USER_AGENT = "llmops-recap-corpus-builder"


@dataclass(frozen=True)
class Repo:
    name: str
    sha: str
    license: str
    url: str


# Commits resolved on 2026-11-30 (`gh api repos/<repo>/commits/<default-branch>`).
REPOS: dict[str, Repo] = {
    r.name: r
    for r in [
        Repo(
            "kubernetes/website",
            "b98428ed6d32869ca780eecdb3ac6e60bbb73ea1",
            "CC-BY-4.0",
            "https://github.com/kubernetes/website",
        ),
        Repo(
            "modelcontextprotocol/modelcontextprotocol",
            "1f91d4918d3ac1bcba1ecfa06832c2ef1429994c",
            "CC-BY-4.0 (documentation; see repository LICENSE for MIT/Apache-2.0 parts)",
            "https://github.com/modelcontextprotocol/modelcontextprotocol",
        ),
        Repo(
            "great-expectations/great_expectations",
            "e08d1a800c8b759c84b820e420f5699392c53a98",
            "Apache-2.0",
            "https://github.com/great-expectations/great_expectations",
        ),
        Repo(
            "mlflow/mlflow",
            "132665360eedf8e065917659fc5266f215c90378",
            "Apache-2.0",
            "https://github.com/mlflow/mlflow",
        ),
        Repo(
            "iterative/dvc.org",
            "e1ba40dabde0ca6e9a8b192b304ff97a586ae4bf",
            "Apache-2.0",
            "https://github.com/iterative/dvc.org",
        ),
        Repo(
            "PrefectHQ/prefect",
            "471c38470a1a1a45683dff25c17e2929774908b3",
            "Apache-2.0",
            "https://github.com/PrefectHQ/prefect",
        ),
        Repo(
            "feast-dev/feast",
            "136e3b102e8e714fb12d39b3b230b2063efbbd7c",
            "Apache-2.0",
            "https://github.com/feast-dev/feast",
        ),
        Repo(
            "iterative/cml",
            "a3a66c74b218b08710f42bf599b066e37cb4cba7",
            "Apache-2.0",
            "https://github.com/iterative/cml",
        ),
        Repo(
            "vllm-project/vllm",
            "ebbbff8d9c4caea0edd653c99e65e1344148ea5c",
            "Apache-2.0",
            "https://github.com/vllm-project/vllm",
        ),
        Repo(
            "argoproj/argo-rollouts",
            "62d3a0a7d1f9cdfe86b7644b7da5a571254e94f4",
            "Apache-2.0",
            "https://github.com/argoproj/argo-rollouts",
        ),
        Repo(
            "evidentlyai/evidently",
            "34771fe41c08ca074d96a52aaf4a45cd640cbaf5",
            "Apache-2.0",
            "https://github.com/evidentlyai/evidently",
        ),
        Repo(
            "shap/shap",
            "fc3e290e97ce12f76d1175d24c6e3023b4ca7d69",
            "MIT",
            "https://github.com/shap/shap",
        ),
    ]
}


@dataclass(frozen=True)
class Doc:
    local: str  # path inside data/corpus/raw/<version>/ (".pt.md" suffix => Portuguese)
    repo: str
    path: str  # path inside the repository
    topic: str
    versions: tuple[str, ...] = ("v1", "v2")


MCP_V1 = "docs/docs/2025-06-18/learn/architecture.mdx"
MCP_V2 = "docs/docs/2026-07-28/learn/architecture.mdx"

DOCS: list[Doc] = [
    # kubernetes
    Doc(
        "kubernetes/overview.md",
        "kubernetes/website",
        "content/en/docs/concepts/overview/_index.md",
        "kubernetes",
    ),
    Doc(
        "kubernetes/overview.pt.md",
        "kubernetes/website",
        "content/pt-br/docs/concepts/overview/_index.md",
        "kubernetes",
    ),
    Doc(
        "kubernetes/components.pt.md",
        "kubernetes/website",
        "content/pt-br/docs/concepts/overview/components.md",
        "kubernetes",
    ),
    # mcp (v2 updates the page to a newer spec version, same local path)
    Doc(
        "mcp/architecture.mdx", "modelcontextprotocol/modelcontextprotocol", MCP_V1, "mcp", ("v1",)
    ),
    Doc(
        "mcp/architecture.mdx", "modelcontextprotocol/modelcontextprotocol", MCP_V2, "mcp", ("v2",)
    ),
    # data-validation
    Doc(
        "great-expectations/gx-overview.md",
        "great-expectations/great_expectations",
        "docs/docusaurus/docs/core/introduction/gx_overview.md",
        "data-validation",
    ),
    Doc(
        "great-expectations/create-an-expectation.md",
        "great-expectations/great_expectations",
        "docs/docusaurus/docs/core/define_expectations/create_an_expectation.md",
        "data-validation",
    ),
    Doc(
        "great-expectations/test-an-expectation.md",
        "great-expectations/great_expectations",
        "docs/docusaurus/docs/core/define_expectations/test_an_expectation.md",
        "data-validation",
    ),
    # experiment-tracking
    Doc(
        "mlflow/tracking.mdx",
        "mlflow/mlflow",
        "docs/docs/classic-ml/tracking/index.mdx",
        "experiment-tracking",
    ),
    Doc(
        "mlflow/tracking-quickstart.mdx",
        "mlflow/mlflow",
        "docs/docs/classic-ml/tracking/quickstart/index.mdx",
        "experiment-tracking",
    ),
    # model-registry
    Doc(
        "mlflow/model-registry.mdx",
        "mlflow/mlflow",
        "docs/docs/classic-ml/model-registry/index.mdx",
        "model-registry",
    ),
    Doc(
        "mlflow/model-registry-tutorial.mdx",
        "mlflow/mlflow",
        "docs/docs/classic-ml/model-registry/tutorial.mdx",
        "model-registry",
    ),
    # dvc
    Doc("dvc/get-started.md", "iterative/dvc.org", "content/docs/start/index.md", "dvc"),
    Doc(
        "dvc/remote-storage.md",
        "iterative/dvc.org",
        "content/docs/user-guide/data-management/remote-storage/index.md",
        "dvc",
    ),
    # pipelines (v2 adds the tasks page)
    Doc(
        "prefect/get-started.mdx", "PrefectHQ/prefect", "docs/v3/get-started/index.mdx", "pipelines"
    ),
    Doc("prefect/flows.mdx", "PrefectHQ/prefect", "docs/v3/concepts/flows.mdx", "pipelines"),
    Doc(
        "prefect/tasks.mdx", "PrefectHQ/prefect", "docs/v3/concepts/tasks.mdx", "pipelines", ("v2",)
    ),
    # cicd
    Doc("cml/readme.md", "iterative/cml", "README.md", "cicd"),
    # deploy-strategies
    Doc(
        "argo-rollouts/canary.md",
        "argoproj/argo-rollouts",
        "docs/features/canary/index.md",
        "deploy-strategies",
    ),
    Doc(
        "argo-rollouts/bluegreen.md",
        "argoproj/argo-rollouts",
        "docs/features/bluegreen.md",
        "deploy-strategies",
    ),
    # monitoring
    Doc("evidently/readme.md", "evidentlyai/evidently", "README.md", "monitoring"),
    Doc(
        "evidently/grafana-data-drift.md",
        "evidentlyai/evidently",
        "examples/grafana/grafana_data_drift_dashboard/README.md",
        "monitoring",
    ),
    Doc(
        "evidently/service.md", "evidentlyai/evidently", "examples/service/README.md", "monitoring"
    ),
    # explainability
    Doc("shap/readme.md", "shap/shap", "README.md", "explainability"),
    # serving (v2 only)
    Doc("vllm/index.md", "vllm-project/vllm", "docs/README.md", "serving", ("v2",)),
    Doc(
        "vllm/quickstart.md",
        "vllm-project/vllm",
        "docs/getting_started/quickstart.md",
        "serving",
        ("v2",),
    ),
    Doc(
        "vllm/automatic-prefix-caching.md",
        "vllm-project/vllm",
        "docs/features/automatic_prefix_caching.md",
        "serving",
        ("v2",),
    ),
    # feature-store (v2 only)
    Doc("feast/introduction.md", "feast-dev/feast", "docs/README.md", "feature-store", ("v2",)),
    Doc(
        "feast/concepts-overview.md",
        "feast-dev/feast",
        "docs/getting-started/concepts/overview.md",
        "feature-store",
        ("v2",),
    ),
    Doc(
        "feast/architecture-overview.md",
        "feast-dev/feast",
        "docs/getting-started/architecture/overview.md",
        "feature-store",
        ("v2",),
    ),
    Doc(
        "feast/feature-view.md",
        "feast-dev/feast",
        "docs/getting-started/concepts/feature-view.md",
        "feature-store",
        ("v2",),
    ),
]


def _get(url: str, *, accept: str | None = None, retries: int = 3) -> bytes:
    headers = {"User-Agent": USER_AGENT}
    if accept:
        headers["Accept"] = accept
    token = os.environ.get("GITHUB_TOKEN")
    if token and url.startswith("https://api.github.com/"):
        headers["Authorization"] = f"Bearer {token}"
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(
                urllib.request.Request(url, headers=headers), timeout=30
            ) as r:
                return r.read()
        except OSError as exc:
            if attempt == retries:
                raise RuntimeError(f"GET {url} failed: {exc}") from exc
            time.sleep(2 * attempt)
    raise AssertionError("unreachable")


def last_commit_date(repo: Repo, path: str) -> str:
    """Date (YYYY-MM-DD) of the last commit touching `path` at the pinned SHA."""
    url = COMMITS_API.format(repo=repo.name, path=quote(path), sha=repo.sha)
    commits = json.loads(_get(url, accept="application/vnd.github+json"))
    if not commits:
        raise RuntimeError(f"No commit found for {repo.name}:{path}@{repo.sha}")
    return commits[0]["commit"]["committer"]["date"][:10]


def build(out_root: Path) -> None:
    for doc in DOCS:
        if doc.repo not in REPOS:
            raise ValueError(f"Unknown repo {doc.repo}")
    dates: dict[tuple[str, str], str] = {}
    for version in ("v1", "v2"):
        vdir = out_root / version
        if vdir.exists():
            shutil.rmtree(vdir)
        manifest: dict[str, str] = {}
        sources: dict[str, dict] = {}
        for doc in DOCS:
            if version not in doc.versions:
                continue
            repo = REPOS[doc.repo]
            url = RAW_URL.format(repo=repo.name, sha=repo.sha, path=doc.path)
            target = vdir / doc.local
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(_get(url))  # bytes as published (LF), identical on every OS
            key = (doc.repo, doc.path)
            if key not in dates:
                dates[key] = last_commit_date(repo, doc.path)
            manifest[doc.local] = doc.topic
            sources[doc.local] = {
                "repo": repo.name,
                "sha": repo.sha,
                "path": doc.path,
                "url": url,
                "license": repo.license,
                "updated_at": dates[key],
                "lang": "pt" if doc.local.endswith((".pt.md", ".pt.mdx")) else "en",
            }
            print(f"[{version}] {doc.local:45s} <- {repo.name}:{doc.path}")
        for name, data in (("manifest.json", manifest), ("sources.json", sources)):
            (vdir / name).write_text(
                json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
                encoding="utf-8",
                newline="\n",
            )
        topics = sorted(set(manifest.values()))
        print(f"[{version}] {len(manifest)} files, {len(topics)} topics: {', '.join(topics)}")
    write_sources_md(out_root / "SOURCES.md")


def write_sources_md(path: Path) -> None:
    lines = [
        "# Fontes do corpus",
        "",
        "Arquivos baixados por `scripts/build_corpus.py` a partir da documentação oficial de",
        "cada ferramenta, num commit fixo. Os textos pertencem aos seus autores e são",
        "redistribuídos aqui sem modificações, sob as licenças abaixo. Os arquivos em si são",
        "versionados com DVC (`data/corpus/raw/v1`, `data/corpus/raw/v2`).",
        "",
        "| Repositório | Commit | Licença |",
        "|---|---|---|",
    ]
    used = sorted({d.repo for d in DOCS})
    for name in used:
        r = REPOS[name]
        lines.append(f"| [{r.name}]({r.url}) | `{r.sha[:12]}` | {r.license} |")
    lines += [
        "",
        "## Arquivos",
        "",
        "| Arquivo local | Versões | Tópico | Origem |",
        "|---|---|---|---|",
    ]
    for d in DOCS:
        r = REPOS[d.repo]
        src = f"[{r.name}/{d.path}]({r.url}/blob/{r.sha}/{d.path})"
        lines.append(f"| `{d.local}` | {', '.join(d.versions)} | {d.topic} | {src} |")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("data/corpus/raw"))
    args = parser.parse_args(argv)
    build(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
