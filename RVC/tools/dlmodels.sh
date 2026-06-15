#!/bin/sh
set -eu

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"

if [ -x "$SCRIPT_DIR/../runtime/python" ]; then
  "$SCRIPT_DIR/../runtime/python" "$SCRIPT_DIR/download_models.py"
else
  python "$SCRIPT_DIR/download_models.py"
fi
