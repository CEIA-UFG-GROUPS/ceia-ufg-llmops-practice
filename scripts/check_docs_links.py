"""Check that the repo paths cited in the class docs exist.

Scanned files: README.md, ROTEIRO-MONITOR.md, k8s/README.md and docs/**/*.md, except
docs/superpowers/ (design history: the plan and the spec cite files as they were planned).

What is checked:

- Markdown links `[text](target)`: resolved relative to the .md file (as GitHub does).
  Links with a scheme (`https://`, `mailto:`) and pure anchors (`#...`) are ignored; a
  `#anchor` suffix is stripped.
- Inline code (single backticks) that looks like a repo path, resolved against the repo
  root first and then against the .md file's directory:
  - tokens with a `/` whose first segment is an existing directory at the repo root or
    next to the .md file (`src/...`, `scripts/...`, `data/...`, `.github/...`). Tokens
    like `BAAI/bge-m3` or `Qwen/Qwen2.5-7B-Instruct-AWQ` (model ids) are thus ignored;
    the price is that a typo in the first segment is not caught;
  - bare file names with a known extension (`compose.yaml`, `.env.example`) or `Makefile`.
  A trailing `:<line>` or `:<line>-<line>` is stripped.

Ignored inline code (documented on purpose):

- anything inside fenced code blocks (```), where commands and diagrams live;
- commands and sentences: tokens with whitespace or starting with `-`;
- URLs and URIs: tokens with `:` left after stripping the line suffix (`http://...`,
  `models:/topic-classifier@champion`, `vllm/vllm-openai:v0.32.0-cu129`, `s3://dvc`);
- globs and placeholders: tokens with any of `* ? { } < > [ ] $ |` or an ellipsis;
- absolute and home paths (`/app/data`, `~/.cache/huggingface`): container or host paths;
- paths generated at run time and git-ignored: under `runtime/`, `reports/` and
  `data/features/` (`reports/drift.html`, `runtime/logs/requests.jsonl`, ...).

DVC: a path counts as present when it exists on disk or when a `.dvc` pointer covers it
(`data/index/embeddings.parquet.dvc`, or `data/corpus/raw/v1.dvc` for files inside
`data/corpus/raw/v1/`), so the check passes in CI without `dvc pull`.

Usage: uv run python scripts/check_docs_links.py   (exit code 1 when a path is missing)
"""

import re
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC_FILES = ("README.md", "ROTEIRO-MONITOR.md", "k8s/README.md")
DOC_DIRS = ("docs",)
EXCLUDED_DIRS = ("docs/superpowers",)
GENERATED_PREFIXES = ("runtime/", "reports/", "data/features/")

FENCE = re.compile(r"^\s*(```|~~~).*?^\s*\1", re.MULTILINE | re.DOTALL)
INLINE_CODE = re.compile(r"(?<!`)`([^`\n]+)`(?!`)")
LINK = re.compile(r"!?\[[^\]\n]*\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
LINE_SUFFIX = re.compile(r":\d+(-\d+)?$")
PLACEHOLDER_CHARS = set("*?{}<>[]$|")
BARE_FILE = re.compile(
    r"^\.?[\w-]+(\.[\w-]+)*\.(md|py|ya?ml|toml|json|jsonl|sh|lock|parquet|html|png|example|cfg)$"
)
BARE_NAMES = {"Makefile"}


@dataclass(frozen=True)
class Missing:
    doc: str
    line: int
    target: str

    def __str__(self) -> str:
        return f"{self.doc}:{self.line}: `{self.target}` não existe"


def doc_files(root: Path = ROOT) -> list[Path]:
    files = [root / f for f in DOC_FILES if (root / f).is_file()]
    excluded = [root / d for d in EXCLUDED_DIRS]
    for d in DOC_DIRS:
        for path in sorted((root / d).rglob("*.md")):
            if not any(path.is_relative_to(e) for e in excluded):
                files.append(path)
    return files


def _blank_fences(text: str) -> str:
    """Replace fenced blocks by blank lines (keeps line numbers right)."""
    return FENCE.sub(lambda m: "\n" * m.group(0).count("\n"), text)


def exists(path: Path, root: Path = ROOT) -> bool:
    """On disk, or covered by a DVC pointer (`<path>.dvc` or `<ancestor>.dvc`)."""
    if path.exists():
        return True
    try:
        rel = path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    parts = rel.parts
    for i in range(len(parts), 0, -1):
        if (root.joinpath(*parts[:i - 1]) / f"{parts[i - 1]}.dvc").is_file():
            return True
    return False


def is_generated(token: str) -> bool:
    return token.lstrip("./").startswith(GENERATED_PREFIXES)


def code_path_candidate(token: str, doc_dir: Path, root: Path = ROOT) -> str | None:
    """The path to check for an inline-code token, or None when it is not a repo path."""
    token = LINE_SUFFIX.sub("", token.strip())
    if not token or any(c.isspace() for c in token) or token.startswith("-"):
        return None
    if ":" in token or "..." in token or "…" in token:
        return None
    if PLACEHOLDER_CHARS & set(token):
        return None
    if token.startswith(("/", "~")) or is_generated(token):
        return None
    if "/" in token:
        first = token.removeprefix("./").split("/", 1)[0]
        if first in ("", ".", ".."):
            return token
        if (root / first).is_dir() or (doc_dir / first).is_dir():
            return token
        return None
    if token in BARE_NAMES or BARE_FILE.match(token):
        return token
    return None


def link_candidate(target: str) -> str | None:
    if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", target) or target.startswith("#"):
        return None
    target = target.split("#", 1)[0]
    if not target or is_generated(target):
        return None
    return target


def check_file(doc: Path, root: Path = ROOT) -> list[Missing]:
    text = _blank_fences(doc.read_text(encoding="utf-8"))
    rel_doc = doc.relative_to(root).as_posix()
    missing: list[Missing] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        for m in LINK.finditer(line):
            target = link_candidate(m.group(1))
            if target is not None and not exists(doc.parent / target, root):
                missing.append(Missing(rel_doc, lineno, target))
        for m in INLINE_CODE.finditer(LINK.sub("", line)):
            token = code_path_candidate(m.group(1), doc.parent, root)
            if token is None:
                continue
            if not (exists(root / token, root) or exists(doc.parent / token, root)):
                missing.append(Missing(rel_doc, lineno, token))
    return missing


def check_repo(root: Path = ROOT) -> list[Missing]:
    return [m for doc in doc_files(root) for m in check_file(doc, root)]


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    docs = doc_files()
    missing = check_repo()
    for m in missing:
        print(m)
    if missing:
        print(f"\n{len(missing)} caminho(s) citado(s) não existem ({len(docs)} arquivos lidos).")
        return 1
    print(f"OK: todos os caminhos citados existem ({len(docs)} arquivos lidos).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
