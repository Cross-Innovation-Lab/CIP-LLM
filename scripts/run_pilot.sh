#!/usr/bin/env bash
# Pilot: run N_SESSIONS (default 5) sessions on one model with one switch
# condition. Default model is gemma; override via MODEL_KEY env var.
# Usage: scripts/run_pilot.sh [N_SESSIONS=5] [SWITCH=10-trial] [MODEL_KEY=gemma]
# SWITCH may be 10-trial|20-trial|30-trial|40-trial; heart pred is on by default (use --no-predict-heart-speedup to disable)
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
PERSONA_PROMPT_PROFILE="${PERSONA_PROMPT_PROFILE:-compact}"
TEMPERATURE="${TEMPERATURE:-0.7}"
TOP_P="${TOP_P:-0.9}"
MAX_TOKENS="${MAX_TOKENS:-200}"

N_SESSIONS="${1:-5}"
SWITCH="${2:-10-trial}"
MODEL_KEY="${3:-gemma}"

case "${MODEL_KEY}" in
  gemma) BASE_URL="http://localhost:8001/v1"; MODEL="gemma-3-27b-it";;
  glm)   BASE_URL="http://localhost:8002/v1"; MODEL="GLM-4-32B-0414";;
  qwen)  BASE_URL="http://localhost:8003/v1"; MODEL="Qwen3-32B-AWQ";;
  *) echo "unknown MODEL_KEY: ${MODEL_KEY}"; exit 1;;
esac

mapfile -t PERSONAS < <(ls "${ROOT}/data/persona"/P*.json 2>/dev/null | head -n "${N_SESSIONS}")
if (( ${#PERSONAS[@]} < N_SESSIONS )); then
  echo "Need at least ${N_SESSIONS} personas under data/persona/; found ${#PERSONAS[@]}." >&2
  echo "Run: scripts/gen_personas.sh ${N_SESSIONS}" >&2
  exit 1
fi

cd "${ROOT}"
i=0
for P in "${PERSONAS[@]}"; do
  i=$((i+1))
  SEED=$((1000 + i))
  echo "[pilot] session ${i}/${N_SESSIONS} persona=$(basename "${P}") seed=${SEED}"
  "${PYTHON_BIN}" -m code.experiment.run_session \
    --base-url "${BASE_URL}" \
    --model "${MODEL}" \
    --persona "${P}" \
    --switch-condition "${SWITCH}" \
    --segment-seed "${SEED}" \
    --iti-seed "${SEED}" \
    --history-policy rolling_30_with_summary \
    --persona-prompt-profile "${PERSONA_PROMPT_PROFILE}" \
    --temperature "${TEMPERATURE}" \
    --top-p "${TOP_P}" \
    --max-tokens "${MAX_TOKENS}" \
    --log-dir "${ROOT}/outs/logs"
done

"${PYTHON_BIN}" -m code.analysis.audit_schema "${ROOT}/results/sessions/parsed" \
  --log-dir "${ROOT}/outs/logs"
"${PYTHON_BIN}" -m code.analysis.session_diagnostics "${ROOT}/results/sessions/parsed" \
  --out "${ROOT}/results/diagnostics/session_diagnostics_pilot_${MODEL_KEY}_${SWITCH}.csv" \
  --log-dir "${ROOT}/outs/logs"
