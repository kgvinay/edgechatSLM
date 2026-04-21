#!/bin/bash
set -euo pipefail

echo "=== EdgeChat-SLM Training ==="
python -m edgechat.training.cli "$@"