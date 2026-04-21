#!/bin/bash
set -euo pipefail

echo "=== EdgeChat-SLM Serving ==="
python -m edgechat.server.cli "$@"