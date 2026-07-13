#!/usr/bin/env bash
# 启动 Qwen3 32B AWQ（配置见 config/Qwen3-32B-AWQ.env）
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "${SCRIPT_DIR}/vllm_serve.sh" "${SCRIPT_DIR}/config/Qwen3-32B-AWQ.env"
