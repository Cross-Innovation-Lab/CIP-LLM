#!/usr/bin/env bash
# 启动 GLM-4 32B 0414（配置见 config/GLM-4-32B-0414.env）
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "${SCRIPT_DIR}/vllm_serve.sh" "${SCRIPT_DIR}/config/GLM-4-32B-0414.env"
