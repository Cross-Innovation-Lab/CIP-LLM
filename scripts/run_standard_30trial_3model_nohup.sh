#!/usr/bin/env bash
# Deprecated wrapper: standard runs are Qwen-only now.
# Forwards to run_standard_30trial_qwen_nohup.sh
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "${SCRIPT_DIR}/run_standard_30trial_qwen_nohup.sh" "${1:-1000}"
