#!/usr/bin/env bash
# Standard experiment: Qwen only, 1000 personas × 30-trial × 90 trials × compact_enhance.
#
# Usage:
#   scripts/run_standard_30trial_qwen.sh
#   BATCH_ID=standard_30trial_1000_v1 scripts/run_standard_30trial_qwen.sh 1000
#
# Defaults:
#   - MODEL_KEYS=qwen (single model)
#   - SKIP_EXISTING_SESSIONS=1 (resume if parsed CSV exists)
#   - CUDA_VISIBLE_DEVICES_OVERRIDE=1,3
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

export CUDA_VISIBLE_DEVICES_OVERRIDE="${CUDA_VISIBLE_DEVICES_OVERRIDE:-1,3}"
export SKIP_PERSONA_GEN="${SKIP_PERSONA_GEN:-1}"
export SKIP_EXISTING_SESSIONS="${SKIP_EXISTING_SESSIONS:-1}"
export PERSONA_MIN_ID="${PERSONA_MIN_ID:-0}"
export MODEL_KEYS="${MODEL_KEYS:-qwen}"
export SWITCH_CONDITIONS="${SWITCH_CONDITIONS:-30-trial}"
export TOTAL_TRIALS="${TOTAL_TRIALS:-90}"
export PERSONA_PROMPT_PROFILE="${PERSONA_PROMPT_PROFILE:-compact_enhance}"
export PROMPT_STRATEGIES="${PROMPT_STRATEGIES:-task_only}"
export HISTORY_CONDITIONS="${HISTORY_CONDITIONS:-full}"
export TEMPERATURE="${TEMPERATURE:-0.7}"
export TOP_P="${TOP_P:-0.9}"
export MAX_TOKENS="${MAX_TOKENS:-200}"
export BURDEN_AFFECT_HINT="${BURDEN_AFFECT_HINT:-0}"
export PREDICT_HEART_SPEEDUP="${PREDICT_HEART_SPEEDUP:-1}"
export BATCH_ID="${BATCH_ID:-standard_30trial_1000_v1}"

N_PERSONAS="${1:-1000}"

echo "[standard-qwen] batch_id=${BATCH_ID}"
echo "[standard-qwen] CUDA_VISIBLE_DEVICES_OVERRIDE=${CUDA_VISIBLE_DEVICES_OVERRIDE}"
echo "[standard-qwen] model=${MODEL_KEYS} n_personas=${N_PERSONAS} skip_existing=${SKIP_EXISTING_SESSIONS}"
echo "[standard-qwen] switch=${SWITCH_CONDITIONS} trials=${TOTAL_TRIALS} profile=${PERSONA_PROMPT_PROFILE} temp=${TEMPERATURE}"

exec bash "${ROOT}/scripts/run_full_sequential.sh" "${N_PERSONAS}"
