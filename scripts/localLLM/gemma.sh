#!/usr/bin/env bash
# 启动 Gemma 3 27B IT（配置见 config/gemma-3-27b-it.env）
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "${SCRIPT_DIR}/vllm_serve.sh" "${SCRIPT_DIR}/config/gemma-3-27b-it.env"
