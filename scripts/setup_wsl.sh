#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
java -version
if ! command -v uv >/dev/null; then
  if [ ! -x "$HOME/.local/bin/uv" ]; then
    echo 'Install uv from its official website first: curl -LsSf https://astral.sh/uv/install.sh | sh' >&2
    exit 1
  fi
  export PATH="$HOME/.local/bin:$PATH"
fi
uv python install 3.11
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements-course.txt
.venv/bin/python -c 'import pyspark; print("PySpark",pyspark.__version__)'
