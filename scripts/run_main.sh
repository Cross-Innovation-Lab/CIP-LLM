#!/usr/bin/env bash
# Main experiment: 3 base models × 3 switch conditions × N personas.
# Usage: scripts/run_main.sh [N_PERSONAS=20]
# Requires: all three vLLM servers (8001 gemma, 8002 glm, 8003 qwen) running.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
PERSONA_PROMPT_PROFILE="${PERSONA_PROMPT_PROFILE:-compact}"
TEMPERATURE="${TEMPERATURE:-0.7}"
TOP_P="${TOP_P:-0.9}"
MAX_TOKENS="${MAX_TOKENS:-200}"

N_PERSONAS="${1:-20}"

mapfile -t PERSONAS < <(ls "${ROOT}/data/persona"/P*.json 2>/dev/null | head -n "${N_PERSONAS}")
if (( ${#PERSONAS[@]} < N_PERSONAS )); then
  echo "Need at least ${N_PERSONAS} personas under data/persona/." >&2
  echo "Run: scripts/gen_personas.sh ${N_PERSONAS}" >&2
  exit 1
fi

declare -A BASE_URLS=(
  [gemma]="http://localhost:8001/v1"
  [glm]="http://localhost:8002/v1"
  [qwen]="http://localhost:8003/v1"
)
declare -A MODEL_NAMES=(
  [gemma]="gemma-3-27b-it"
  [glm]="GLM-4-32B-0414"
  [qwen]="Qwen3-32B-AWQ"
)

SWITCH_CONDS=(10-trial 20-trial 40-trial)
MODEL_KEYS=(gemma glm qwen)

cd "${ROOT}"
total=$(( ${#PERSONAS[@]} * ${#SWITCH_CONDS[@]} * ${#MODEL_KEYS[@]} ))
done_n=0
for MK in "${MODEL_KEYS[@]}"; do
  BASE_URL="${BASE_URLS[${MK}]}"
  MODEL="${MODEL_NAMES[${MK}]}"
  for SW in "${SWITCH_CONDS[@]}"; do
    i=0
    for P in "${PERSONAS[@]}"; do
      i=$((i+1))
      SEED=$((1000 + i))
      done_n=$((done_n+1))
      echo "[main ${done_n}/${total}] model=${MK} switch=${SW} persona=$(basename "${P}")"
      "${PYTHON_BIN}" -m code.experiment.run_session \
        --base-url "${BASE_URL}" \
        --model "${MODEL}" \
        --persona "${P}" \
        --switch-condition "${SW}" \
        --segment-seed "${SEED}" \
        --iti-seed "${SEED}" \
        --history-policy rolling_30_with_summary \
        --persona-prompt-profile "${PERSONA_PROMPT_PROFILE}" \
        --temperature "${TEMPERATURE}" \
        --top-p "${TOP_P}" \
        --max-tokens "${MAX_TOKENS}" \
        --log-dir "${ROOT}/outs/logs"
    done
  done
done

echo "[main] auditing and diagnosing..."
"${PYTHON_BIN}" -m code.analysis.audit_schema "${ROOT}/results/sessions/parsed" \
  --log-dir "${ROOT}/outs/logs"
"${PYTHON_BIN}" -m code.analysis.session_diagnostics "${ROOT}/results/sessions/parsed" \
  --out "${ROOT}/results/diagnostics/session_diagnostics_main.csv" \
  --log-dir "${ROOT}/outs/logs"
echo "[main] done."
