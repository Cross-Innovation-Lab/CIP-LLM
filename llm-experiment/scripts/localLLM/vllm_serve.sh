#!/usr/bin/env bash
# 通用 vLLM 启动器：读取 .env 配置文件后执行 `vllm serve`。
# 用法: ./vllm_serve.sh /path/to/model.env
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_FILE="${1:-}"

if [[ -z "${CONFIG_FILE}" ]]; then
  echo "用法: $0 <配置文件.env>"
  echo "示例: $0 \"${SCRIPT_DIR}/config/gemma-3-27b-it.env\""
  exit 1
fi

if [[ ! -f "${CONFIG_FILE}" ]]; then
  echo "未找到配置文件: ${CONFIG_FILE}"
  exit 1
fi

# shellcheck disable=SC1090
set -a
# shellcheck source=/dev/null
source "${CONFIG_FILE}"
set +a

# Allow experiment runners to override GPU selection without editing .env files.
if [[ -n "${CUDA_VISIBLE_DEVICES_OVERRIDE:-}" ]]; then
  export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES_OVERRIDE}"
fi

: "${VLLM_MODEL_PATH:?请在配置文件中设置 VLLM_MODEL_PATH}"

# GPU 选择：建议在 .env 中显式设置
# 1) CUDA_VISIBLE_DEVICES=0 / 0,1（最优先）
# 2) GPU_DEVICE_IDS=0 / 0,1（兼容别名，会同步到 CUDA_VISIBLE_DEVICES）
# 3) DEVICE_IDS=0 / 0,1（兼容旧写法，会同步到 CUDA_VISIBLE_DEVICES）
if [[ -n "${GPU_DEVICE_IDS:-}" && -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  export CUDA_VISIBLE_DEVICES="${GPU_DEVICE_IDS}"
fi
if [[ -n "${DEVICE_IDS:-}" && -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  export CUDA_VISIBLE_DEVICES="${DEVICE_IDS}"
fi

# 默认可执行文件为 vllm；若未安装 CLI，可在 .env 中设置:
#   VLLM_USE_PYTHON_MODULE=1
#   PYTHON_BIN=python3
VLLM_USE_PYTHON_MODULE="${VLLM_USE_PYTHON_MODULE:-0}"
PYTHON_BIN="${PYTHON_BIN:-python}"
VLLM_BIN="${VLLM_BIN:-vllm}"

VLLM_HOST="${VLLM_HOST:-0.0.0.0}"
VLLM_PORT="${VLLM_PORT:-8000}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-256}"
DTYPE="${DTYPE:-auto}"
# vLLM 的计算设备（可选）：auto/cuda/cpu/...
VLLM_DEVICE="${VLLM_DEVICE:-}"

if [[ "${VLLM_USE_PYTHON_MODULE}" == "1" ]]; then
  args=(
    "${PYTHON_BIN}" -m vllm serve "${VLLM_MODEL_PATH}"
  )
else
  args=(
    "${VLLM_BIN}" serve "${VLLM_MODEL_PATH}"
  )
fi

args+=(
  --host "${VLLM_HOST}"
  --port "${VLLM_PORT}"
  --tensor-parallel-size "${TENSOR_PARALLEL_SIZE}"
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}"
  --max-model-len "${MAX_MODEL_LEN}"
  --max-num-seqs "${MAX_NUM_SEQS}"
  --dtype "${DTYPE}"
)

if [[ -n "${VLLM_DEVICE}" ]]; then
  args+=(--device "${VLLM_DEVICE}")
fi

_trust="${TRUST_REMOTE_CODE:-false}"
if [[ "${_trust}" == "1" || "${_trust}" == "true" ]]; then
  args+=(--trust-remote-code)
fi

if [[ -n "${QUANTIZATION:-}" ]]; then
  args+=(--quantization "${QUANTIZATION}")
fi

if [[ -n "${KV_CACHE_DTYPE:-}" ]]; then
  args+=(--kv-cache-dtype "${KV_CACHE_DTYPE}")
fi

if [[ -n "${SERVED_MODEL_NAME:-}" ]]; then
  args+=(--served-model-name "${SERVED_MODEL_NAME}")
fi

if [[ -n "${API_KEY:-}" ]]; then
  args+=(--api-key "${API_KEY}")
fi

if [[ -n "${VLLM_ALLOW_LONG_MAX_MODEL_LEN:-}" ]]; then
  export VLLM_ALLOW_LONG_MAX_MODEL_LEN
fi

if [[ -n "${HF_OVERRIDES:-}" ]]; then
  args+=(--hf-overrides "${HF_OVERRIDES}")
fi

if [[ -n "${DEFAULT_CHAT_TEMPLATE_KWARGS:-}" ]]; then
  args+=(--default-chat-template-kwargs "${DEFAULT_CHAT_TEMPLATE_KWARGS}")
fi

if [[ -n "${EXTRA_VLLM_ARGS:-}" ]]; then
  # shellcheck disable=SC2206
  read -r -a _extra <<< "${EXTRA_VLLM_ARGS}"
  args+=("${_extra[@]}")
fi

_gpu_msg="${CUDA_VISIBLE_DEVICES:-未设置（使用系统可见的全部 GPU）}"
echo "[vllm_serve] CUDA_VISIBLE_DEVICES=${_gpu_msg}"
echo "[vllm_serve] VLLM_DEVICE=${VLLM_DEVICE:-未设置（vLLM默认自动选择）}"
echo "[vllm_serve] 监听 ${VLLM_HOST}:${VLLM_PORT} 模型路径: ${VLLM_MODEL_PATH}"
exec "${args[@]}"
