#!/bin/bash
set -euo pipefail

echo "=== EdgeChat-SLM Evaluation ==="
python -m edgechat.eval.cli "$@"