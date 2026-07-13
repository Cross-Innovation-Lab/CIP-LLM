#!/usr/bin/env bash
# Launch Qwen-only standard experiment in background via nohup.
#
# Usage:
#   scripts/run_standard_30trial_qwen_nohup.sh
#
# Resume the existing batch (skip 18+ completed Qwen CSVs):
#   BATCH_ID=standard_30trial_1000_v1 \
#     scripts/run_standard_30trial_qwen_nohup.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

N_PERSONAS="${1:-1000}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
BATCH_ID="${BATCH_ID:-standard_30trial_1000_v1}"
CUDA_VISIBLE_DEVICES_OVERRIDE="${CUDA_VISIBLE_DEVICES_OVERRIDE:-1,3}"
SKIP_EXISTING_SESSIONS="${SKIP_EXISTING_SESSIONS:-1}"

mkdir -p "${ROOT}/outs/logs/${BATCH_ID}"
RUN_LOG="${ROOT}/outs/logs/${BATCH_ID}/standard_30trial_qwen_$(date +%Y%m%d_%H%M%S).log"
PID_FILE="${ROOT}/outs/logs/${BATCH_ID}/standard_30trial_qwen.pid"

nohup env \
  PYTHON_BIN="${PYTHON_BIN}" \
  BATCH_ID="${BATCH_ID}" \
  CUDA_VISIBLE_DEVICES_OVERRIDE="${CUDA_VISIBLE_DEVICES_OVERRIDE}" \
  SKIP_PERSONA_GEN=1 \
  SKIP_EXISTING_SESSIONS="${SKIP_EXISTING_SESSIONS}" \
  PERSONA_MIN_ID=0 \
  MODEL_KEYS=qwen \
  SWITCH_CONDITIONS=30-trial \
  TOTAL_TRIALS=90 \
  PERSONA_PROMPT_PROFILE=compact_enhance \
  PROMPT_STRATEGIES=task_only \
  HISTORY_CONDITIONS=full \
  TEMPERATURE=0.7 \
  TOP_P=0.9 \
  MAX_TOKENS=200 \
  BURDEN_AFFECT_HINT=0 \
  bash "${ROOT}/scripts/run_standard_30trial_qwen.sh" "${N_PERSONAS}" > "${RUN_LOG}" 2>&1 &
PID="$!"
echo "${PID}" > "${PID_FILE}"

echo "started"
echo "batch_id=${BATCH_ID}"
echo "n_personas=${N_PERSONAS}"
echo "model_keys=qwen"
echo "skip_existing_sessions=${SKIP_EXISTING_SESSIONS}"
echo "switch_conditions=30-trial"
echo "total_trials=90"
echo "persona_prompt_profile=compact_enhance"
echo "qwen_quantization=awq_marlin (see scripts/localLLM/config/Qwen3-32B-AWQ.env)"
echo "cuda_visible_devices_override=${CUDA_VISIBLE_DEVICES_OVERRIDE}"
echo "pid=${PID}"
echo "pid_file=${PID_FILE}"
echo "log_file=${RUN_LOG}"
