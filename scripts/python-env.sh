#!/bin/zsh
# Creates python/.venv (Python 3.11) with python/requirements.txt, or requirements-dev.txt with "dev".
set -euo pipefail
ROOT="${0:A:h:h}"
VENV="$ROOT/python/.venv"
REQ="$ROOT/python/requirements${1:+-$1}.txt"
if command -v uv >/dev/null; then
    [[ -x "$VENV/bin/python" ]] || uv venv -q -p 3.11 "$VENV"
    uv pip install -q -p "$VENV" -r "$REQ"
else
    [[ -x "$VENV/bin/python" ]] || python3 -m venv "$VENV"
    "$VENV/bin/pip" install -q -r "$REQ"
fi
