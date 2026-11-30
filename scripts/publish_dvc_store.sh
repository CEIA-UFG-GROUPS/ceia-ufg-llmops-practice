#!/usr/bin/env bash
# Publish the DVC-tracked data to a public Hugging Face Dataset, under `dvc-store/`,
# so students can `dvc pull` it anonymously through the `public` (HTTP) remote.
#
# Usage (maintainers only, run once after `dvc add` + `git commit`):
#   huggingface-cli login            # or: export HF_TOKEN=...
#   scripts/publish_dvc_store.sh <hf-user-or-org>/llmops-recap
#
# Then point the `public` remote at the dataset (replacing CHANGE_ME) and commit:
#   uv run dvc remote modify public url \
#     https://huggingface.co/datasets/<hf-user-or-org>/llmops-recap/resolve/main/dvc-store
set -euo pipefail

REPO_ID="${1:-${HF_DATASET_REPO:-}}"
if [[ -z "${REPO_ID}" ]]; then
  echo "usage: $0 <hf-user-or-org>/<dataset-name>   (or set HF_DATASET_REPO)" >&2
  exit 1
fi

cd "$(git rev-parse --show-toplevel)"

# Prefer an installed CLI; fall back to running it through uvx (no global install needed).
if command -v huggingface-cli >/dev/null 2>&1; then
  HF_CLI=(huggingface-cli)
else
  HF_CLI=(uvx --from huggingface_hub huggingface-cli)
fi

STAGING="$(mktemp -d)"
cleanup() {
  uv run dvc remote remove --local hf-staging >/dev/null 2>&1 || true
  rm -rf "${STAGING}"
}
trap cleanup EXIT

# Export exactly the objects referenced by the current .dvc files, in the remote layout
# (files/md5/xx/...) that DVC's HTTP remote expects. `--local` keeps this temporary
# remote out of the committed .dvc/config.
uv run dvc remote add --local hf-staging "${STAGING}"
uv run dvc push -r hf-staging

echo "Uploading $(find "${STAGING}" -type f | wc -l) objects to datasets/${REPO_ID}/dvc-store ..."
"${HF_CLI[@]}" upload "${REPO_ID}" "${STAGING}" dvc-store \
  --repo-type dataset \
  --commit-message "Update DVC store"

echo "Done. Public remote URL:"
echo "  https://huggingface.co/datasets/${REPO_ID}/resolve/main/dvc-store"
