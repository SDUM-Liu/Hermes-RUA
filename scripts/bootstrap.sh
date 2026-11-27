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
UV_PROJECT_ENVIRONMENT="$project/.venv" "$uv_bin" sync --project .upstream/hermes --python 3.14 --frozen --no-dev
"$uv_bin" pip install --python .venv/bin/python -e '.[geometry]'
