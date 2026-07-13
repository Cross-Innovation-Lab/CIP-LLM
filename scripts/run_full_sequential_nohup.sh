#!/usr/bin/env bash
# Launch full sequential run in background via nohup.
#
# Usage:
#  BATCH_ID=pool_new20_burden_HINT  \
#  BURDEN_AFFECT_HINT=1 
#  SKIP_PERSONA_GEN=1 \
# PERSONA_MIN_ID=20260419081 \
# PERSONA_PROMPT_PROFILE=compact_enhance \
# scripts/run_full_sequential_nohup.sh 20
#
# Optional env vars:
#   PYTHON_BIN=python3
#   SEED_BASE=20260419000
#   PROMPT_STRATEGIES="task_only anxiety_reminder"
#   PROMPT_STRATEGY=task_only|anxiety_reminder  # legacy single-strategy override
#   BURDEN_AFFECT_HINT=0|1
#   PREDICT_HEART_SPEEDUP=0|1
#   TOTAL_TRIALS=90
#   BATCH_ID=history_ab_20260511
#   HISTORY_CONDITIONS="raw_window rolling_summary"
#   HISTORY_WINDOW_TRIALS=20
#   INCLUDE_FULL_HISTORY=0|1
#   SWITCH_CONDITIONS="30-trial"  # default: 10-trial 20-trial 40-trial
#   PERSONA_PROMPT_PROFILE=compact|compact_enhance|full
#   TEMPERATURE=0.7
#   TOP_P=0.9
#   MAX_TOKENS=200
#   SKIP_PERSONA_GEN=0|1
#   PERSONA_MIN_ID=20260419081
#   MODEL_KEYS="glm" | "qwen" | "gemma glm qwen"  # default: qwen
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
N_PERSONAS="${1:-20}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
SEED_BASE="${SEED_BASE:-20260419000}"
# PROMPT_STRATEGIES="${PROMPT_STRATEGIES:-${PROMPT_STRATEGY:-task_only anxiety_reminder}}"
PROMPT_STRATEGIES="${PROMPT_STRATEGIES:-${PROMPT_STRATEGY:-task_only}}"
BATCH_ID="${BATCH_ID:-history_$(date +%Y%m%d_%H%M%S)}"
HISTORY_CONDITIONS="${HISTORY_CONDITIONS:-full}"
# HISTORY_CONDITIONS="${HISTORY_CONDITIONS:-full raw_window rolling_summary}"
HISTORY_WINDOW_TRIALS="${HISTORY_WINDOW_TRIALS:-20}"
INCLUDE_FULL_HISTORY="${INCLUDE_FULL_HISTORY:-1}"
SWITCH_CONDITIONS="${SWITCH_CONDITIONS:-}"
PERSONA_PROMPT_PROFILE="${PERSONA_PROMPT_PROFILE:-compact_enhance}"
TEMPERATURE="${TEMPERATURE:-0.7}"
TOP_P="${TOP_P:-0.9}"
MAX_TOKENS="${MAX_TOKENS:-200}"
BURDEN_AFFECT_HINT="${BURDEN_AFFECT_HINT:-0}"
PREDICT_HEART_SPEEDUP="${PREDICT_HEART_SPEEDUP:-1}"
TOTAL_TRIALS="${TOTAL_TRIALS:-}"
SKIP_PERSONA_GEN="${SKIP_PERSONA_GEN:-0}"
PERSONA_MIN_ID="${PERSONA_MIN_ID:-0}"
MODEL_KEYS="${MODEL_KEYS:-}"

mkdir -p "${ROOT}/outs/logs/${BATCH_ID}"
RUN_LOG="${ROOT}/outs/logs/${BATCH_ID}/full_sequential_nohup_$(date +%Y%m%d_%H%M%S).log"
PID_FILE="${ROOT}/outs/logs/${BATCH_ID}/full_sequential_nohup.pid"

nohup env \
  PYTHON_BIN="${PYTHON_BIN}" \
  SEED_BASE="${SEED_BASE}" \
  PROMPT_STRATEGIES="${PROMPT_STRATEGIES}" \
  BATCH_ID="${BATCH_ID}" \
  HISTORY_CONDITIONS="${HISTORY_CONDITIONS}" \
  HISTORY_WINDOW_TRIALS="${HISTORY_WINDOW_TRIALS}" \
  INCLUDE_FULL_HISTORY="${INCLUDE_FULL_HISTORY}" \
  SWITCH_CONDITIONS="${SWITCH_CONDITIONS}" \
  PERSONA_PROMPT_PROFILE="${PERSONA_PROMPT_PROFILE}" \
  TEMPERATURE="${TEMPERATURE}" \
  TOP_P="${TOP_P}" \
  MAX_TOKENS="${MAX_TOKENS}" \
  BURDEN_AFFECT_HINT="${BURDEN_AFFECT_HINT}" \
  PREDICT_HEART_SPEEDUP="${PREDICT_HEART_SPEEDUP}" \
  TOTAL_TRIALS="${TOTAL_TRIALS}" \
  SKIP_PERSONA_GEN="${SKIP_PERSONA_GEN}" \
  PERSONA_MIN_ID="${PERSONA_MIN_ID}" \
  MODEL_KEYS="${MODEL_KEYS}" \
  bash "${ROOT}/scripts/run_full_sequential.sh" "${N_PERSONAS}" > "${RUN_LOG}" 2>&1 &
PID="$!"
echo "${PID}" > "${PID_FILE}"

echo "started"
echo "batch_id=${BATCH_ID}"
echo "n_personas=${N_PERSONAS}"
echo "python_bin=${PYTHON_BIN}"
echo "seed_base=${SEED_BASE}"
echo "prompt_strategies=${PROMPT_STRATEGIES}"
echo "history_conditions=${HISTORY_CONDITIONS}"
echo "history_window_trials=${HISTORY_WINDOW_TRIALS}"
echo "include_full_history=${INCLUDE_FULL_HISTORY}"
echo "switch_conditions=${SWITCH_CONDITIONS:-10-trial 20-trial 40-trial}"
echo "persona_prompt_profile=${PERSONA_PROMPT_PROFILE}"
echo "temperature=${TEMPERATURE}"
echo "top_p=${TOP_P}"
echo "max_tokens=${MAX_TOKENS}"
echo "burden_affect_hint=${BURDEN_AFFECT_HINT}"
echo "predict_heart_speedup=${PREDICT_HEART_SPEEDUP}"
echo "total_trials=${TOTAL_TRIALS:-layout default}"
echo "skip_persona_gen=${SKIP_PERSONA_GEN}"
echo "persona_min_id=${PERSONA_MIN_ID}"
echo "model_keys=${MODEL_KEYS:-qwen}"
echo "pid=${PID}"
echo "pid_file=${PID_FILE}"
echo "log_file=${RUN_LOG}"
