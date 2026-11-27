#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
release=8fc0374447313e276f6b9a2764bfc750190c966a
if [[ ! -f .upstream/hermes/uv.lock ]]; then
  mkdir -p .upstream/hermes
  curl -fLsS "https://codeload.github.com/NousResearch/hermes-agent/tar.gz/$release" | tar -xz -C .upstream/hermes --strip-components=1
fi
uv_bin="${UV_BIN:-uv}"
project="$PWD"
if [[ -n "${UV_DEFAULT_INDEX:-}" ]]; then
  # Preserve the upstream resolution and verify each distribution hash at the selected index.
  "$uv_bin" export --project .upstream/hermes --frozen --extra mcp --no-dev --no-emit-project --format requirements-txt > .upstream/locked.txt
  if [[ ! -x .venv/bin/python ]]; then "$uv_bin" venv --python 3.14 .venv; fi
  "$uv_bin" pip install --python .venv/bin/python --no-deps --require-hashes -r .upstream/locked.txt
  "$uv_bin" pip install --python .venv/bin/python --no-deps -e .upstream/hermes
else
  UV_PROJECT_ENVIRONMENT="$project/.venv" "$uv_bin" sync --project .upstream/hermes --python 3.14 --frozen --extra mcp --no-dev
fi
"$uv_bin" pip install --python .venv/bin/python -e '.[geometry]'
