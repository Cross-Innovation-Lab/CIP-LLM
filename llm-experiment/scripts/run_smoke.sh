#!/usr/bin/env bash
# Smoke test: run one LLM session end-to-end.
# Pre-req: Gemma vLLM server is up on :8001 (scripts/localLLM/gemma.sh).
# Usage: scripts/run_smoke.sh [PERSONA_JSON] [MODEL_KEY=gemma]
# Optional: SWITCH_CONDITION=30-trial PREDICT_HEART_SPEEDUP=0 (disable heart pred via --no-predict-heart-speedup)
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
PERSONA_PROMPT_PROFILE="${PERSONA_PROMPT_PROFILE:-compact}"
TEMPERATURE="${TEMPERATURE:-0.7}"
TOP_P="${TOP_P:-0.9}"
MAX_TOKENS="${MAX_TOKENS:-200}"

PERSONA_JSON="${1:-}"
MODEL_KEY="${2:-gemma}"

case "${MODEL_KEY}" in
  gemma) BASE_URL="http://localhost:8001/v1"; MODEL="gemma-3-27b-it";;
  glm)   BASE_URL="http://localhost:8002/v1"; MODEL="GLM-4-32B-0414";;
  qwen)  BASE_URL="http://localhost:8003/v1"; MODEL="Qwen3-32B-AWQ";;
  *) echo "unknown MODEL_KEY: ${MODEL_KEY}"; exit 1;;
esac

if [[ -z "${PERSONA_JSON}" ]]; then
  PERSONA_JSON="$(ls "${ROOT}/data/persona"/P*.json 2>/dev/null | head -n 1 || true)"
  if [[ -z "${PERSONA_JSON}" ]]; then
    echo "No personas found. Run scripts/gen_personas.sh first." >&2
    exit 1
  fi
fi

cd "${ROOT}"
"${PYTHON_BIN}" -m code.experiment.run_session \
  --base-url "${BASE_URL}" \
  --model "${MODEL}" \
  --persona "${PERSONA_JSON}" \
  --switch-condition 10-trial \
  --segment-seed 1 \
  --iti-seed 1 \
  --history-policy rolling_30_with_summary \
  --persona-prompt-profile "${PERSONA_PROMPT_PROFILE}" \
  --temperature "${TEMPERATURE}" \
  --top-p "${TOP_P}" \
  --max-tokens "${MAX_TOKENS}" \
  --log-dir "${ROOT}/outs/logs"
