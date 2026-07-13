#!/usr/bin/env bash
# Full run on limited GPUs: run models sequentially (gemma -> glm -> qwen).
# It auto-generates personas, starts one vLLM service at a time, runs all sessions,
# and then stops that service before moving to the next model.
#
# Usage:
#   INCLUDE_FULL_HISTORY=1 \
# BATCH_ID=history_ab_full_20260511 \
# scripts/run_full_sequential_nohup.sh 20
#
# Optional env vars:
#   PYTHON_BIN=python3
#   SEED_BASE=20260419000
#   PROMPT_STRATEGIES="task_only anxiety_reminder"
#   PROMPT_STRATEGY=task_only|anxiety_reminder  # legacy single-strategy override
#   BURDEN_AFFECT_HINT=0|1
#   PREDICT_HEART_SPEEDUP=0|1
#   TOTAL_TRIALS=90   # 30-trial default is 90; set 120 for 4×30 legacy layout
#   BATCH_ID=history_ab_20260511
#   HISTORY_CONDITIONS="raw_window rolling_summary"
#   HISTORY_WINDOW_TRIALS=20
#   INCLUDE_FULL_HISTORY=0|1
#   SWITCH_CONDITIONS="10-trial 20-trial 40-trial"  # default: all three; e.g. "30-trial" for human align
#   PERSONA_PROMPT_PROFILE=compact|compact_enhance|full
#   TEMPERATURE=0.7
#   TOP_P=0.9
#   MAX_TOKENS=200
#   SKIP_PERSONA_GEN=0|1          # 1 = 不重新生成，只用 data/persona 已有文件
#   SKIP_EXISTING_SESSIONS=0|1  # 1 = 若 parsed CSV 已存在则跳过该 session（断点续跑）
#   PERSONA_MIN_ID=20260419081  # 只选用 ID >= 该值的 persona（新池从 P81 起）

# 参考指令




set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
SEED_BASE="${SEED_BASE:-20260419000}"
HISTORY_WINDOW_TRIALS="${HISTORY_WINDOW_TRIALS:-20}"
INCLUDE_FULL_HISTORY="${INCLUDE_FULL_HISTORY:-0}"
PERSONA_PROMPT_PROFILE="${PERSONA_PROMPT_PROFILE:-compact}"
TEMPERATURE="${TEMPERATURE:-0.7}"
TOP_P="${TOP_P:-0.9}"
MAX_TOKENS="${MAX_TOKENS:-200}"
BURDEN_AFFECT_HINT="${BURDEN_AFFECT_HINT:-0}"
PREDICT_HEART_SPEEDUP="${PREDICT_HEART_SPEEDUP:-1}"
TOTAL_TRIALS="${TOTAL_TRIALS:-}"
BATCH_ID="${BATCH_ID:-history_$(date +%Y%m%d_%H%M%S)}"
N_PERSONAS="${1:-20}"
SKIP_PERSONA_GEN="${SKIP_PERSONA_GEN:-0}"
SKIP_EXISTING_SESSIONS="${SKIP_EXISTING_SESSIONS:-0}"
PERSONA_MIN_ID="${PERSONA_MIN_ID:-0}"

if [[ -n "${PROMPT_STRATEGIES:-}" ]]; then
  # shellcheck disable=SC2206
  PROMPT_STRATS=(${PROMPT_STRATEGIES})
elif [[ -n "${PROMPT_STRATEGY:-}" ]]; then
  # Backward compatibility for callers that intentionally run one strategy.
  PROMPT_STRATS=(${PROMPT_STRATEGY})
else
  PROMPT_STRATS=(task_only anxiety_reminder)
fi

if [[ -n "${HISTORY_CONDITIONS:-}" ]]; then
  # shellcheck disable=SC2206
  HISTORY_CONDS=(${HISTORY_CONDITIONS})
else
  HISTORY_CONDS=(raw_window rolling_summary)
  if [[ "${INCLUDE_FULL_HISTORY}" == "1" ]]; then
    HISTORY_CONDS+=(full)
  fi
fi

if [[ -n "${SWITCH_CONDITIONS:-}" ]]; then
  # shellcheck disable=SC2206
  SWITCH_CONDS=(${SWITCH_CONDITIONS})
else
  SWITCH_CONDS=(10-trial 20-trial 40-trial)
fi
for _sw in "${SWITCH_CONDS[@]}"; do
  case "${_sw}" in
    10-trial|20-trial|30-trial|40-trial) ;;
    *)
      echo "[full] ERROR: invalid switch condition: ${_sw} (allowed: 10-trial 20-trial 30-trial 40-trial)" >&2
      exit 1
      ;;
  esac
done

# MODEL_KEYS=(gemma glm qwen)
if [[ -n "${MODEL_KEYS:-}" ]]; then
  # shellcheck disable=SC2206
  MODEL_KEYS=(${MODEL_KEYS})
else
  MODEL_KEYS=(gemma)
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

# declare -A MODEL_NAMES=(
#   [gemma]="gemma-3-27b-it"
#   [glm]="GLM-4-32B-0414"
#   [qwen]="Qwen3-32B-AWQ"
# )

BATCH_ROOT="${ROOT}/results/batches/${BATCH_ID}"
LOG_DIR="${ROOT}/outs/logs/${BATCH_ID}"

mkdir -p "${LOG_DIR}" "${BATCH_ROOT}/config" "${BATCH_ROOT}/sessions/raw" "${BATCH_ROOT}/sessions/parsed" "${BATCH_ROOT}/diagnostics"

cat > "${BATCH_ROOT}/config/run_config.json" <<EOF
{
  "batch_id": "${BATCH_ID}",
  "n_personas": ${N_PERSONAS},
  "seed_base": ${SEED_BASE},
  "prompt_strategies": "$(printf '%s ' "${PROMPT_STRATS[@]}" | sed 's/ $//')",
  "burden_affect_hint": "${BURDEN_AFFECT_HINT}",
  "predict_heart_speedup": "${PREDICT_HEART_SPEEDUP}",
  "total_trials": "${TOTAL_TRIALS:-null}",
  "history_conditions": "$(printf '%s ' "${HISTORY_CONDS[@]}" | sed 's/ $//')",
  "switch_conditions": "$(printf '%s ' "${SWITCH_CONDS[@]}" | sed 's/ $//')",
  "history_window_trials": ${HISTORY_WINDOW_TRIALS},
  "include_full_history": "${INCLUDE_FULL_HISTORY}",
  "persona_prompt_profile": "${PERSONA_PROMPT_PROFILE}",
  "temperature": ${TEMPERATURE},
  "top_p": ${TOP_P},
  "max_tokens": ${MAX_TOKENS},
  "skip_persona_gen": "${SKIP_PERSONA_GEN}",
  "skip_existing_sessions": "${SKIP_EXISTING_SESSIONS}",
  "persona_min_id": ${PERSONA_MIN_ID},
  "created_at": "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
}
EOF

stop_port_if_busy() {
  local port="$1"
  local pid
  mapfile -t _port_pids < <(lsof -ti "tcp:${port}" 2>/dev/null || true)
  if (( ${#_port_pids[@]} == 0 )); then
    return 0
  fi
  echo "[full] stopping process(es) on port ${port} (pids=${_port_pids[*]})"
  for pid in "${_port_pids[@]}"; do
    kill "${pid}" 2>/dev/null || true
  done
  sleep 2
  for pid in "${_port_pids[@]}"; do
    if kill -0 "${pid}" 2>/dev/null; then
      kill -9 "${pid}" 2>/dev/null || true
    fi
  done
}

model_port() {
  case "$1" in
    gemma) echo 8001 ;;
    glm) echo 8002 ;;
    qwen) echo 8003 ;;
    *) echo "[full] ERROR: unknown model key: $1" >&2; return 1 ;;
  esac
}

start_server() {
  local model_key="$1"
  local base_url="${BASE_URLS[${model_key}]}"
  local script="${ROOT}/scripts/localLLM/${model_key}.sh"
  local log_file="${LOG_DIR}/vllm_${model_key}_$(date +%Y%m%d_%H%M%S).log"

  # Only clear this model's port so parallel batches (e.g. glm + qwen) can coexist.
  stop_port_if_busy "$(model_port "${model_key}")"

  echo "[full] starting ${model_key} server via ${script}"
  bash "${script}" > "${log_file}" 2>&1 &
  SERVER_PID="$!"
  echo "[full] ${model_key} server pid=${SERVER_PID}, log=${log_file}"

  # Wait until /v1/models is responsive.
  local ok="0"
  for _ in $(seq 1 600); do
    if curl -sS --max-time 5 "${base_url}/models" >/dev/null 2>&1; then
      ok="1"
      break
    fi
    sleep 2
  done
  if [[ "${ok}" != "1" ]]; then
    echo "[full] ERROR: ${model_key} server failed to become ready at ${base_url}" >&2
    return 1
  fi
  echo "[full] ${model_key} server ready at ${base_url}"
}

stop_server() {
  local pid="$1"
  if [[ -z "${pid}" ]]; then
    return 0
  fi
  if kill -0 "${pid}" 2>/dev/null; then
    kill "${pid}" || true
    sleep 2
    if kill -0 "${pid}" 2>/dev/null; then
      kill -9 "${pid}" || true
    fi
  fi
}

cd "${ROOT}"

if [[ "${SKIP_PERSONA_GEN}" == "1" ]]; then
  echo "[full] SKIP_PERSONA_GEN=1: using existing personas under data/persona/"
else
  echo "[full] generating ${N_PERSONAS} personas (seed_base=${SEED_BASE})"
  PYTHON_BIN="${PYTHON_BIN}" bash "${ROOT}/scripts/gen_personas.sh" "${N_PERSONAS}" "${SEED_BASE}"
fi

mapfile -t PERSONAS < <(
  for f in "${ROOT}/data/persona"/P*.json; do
    [[ -f "${f}" ]] || continue
    pid_num="${f##*/}"
    pid_num="${pid_num%.json}"
    pid_num="${pid_num#P}"
    if [[ "${PERSONA_MIN_ID}" == "0" || "${pid_num}" -ge "${PERSONA_MIN_ID}" ]]; then
      printf '%s\n' "${f}"
    fi
  done | sort | head -n "${N_PERSONAS}"
)
if (( ${#PERSONAS[@]} < N_PERSONAS )); then
  echo "[full] ERROR: expected ${N_PERSONAS} personas (min_id=${PERSONA_MIN_ID}), found ${#PERSONAS[@]}" >&2
  exit 1
fi
echo "[full] persona pool: min_id=${PERSONA_MIN_ID} selected $(basename -a "${PERSONAS[@]}" | tr '\n' ' ')"

total=$(( ${#MODEL_KEYS[@]} * ${#PROMPT_STRATS[@]} * ${#HISTORY_CONDS[@]} * ${#SWITCH_CONDS[@]} * ${#PERSONAS[@]} ))
done_n=0

for MK in "${MODEL_KEYS[@]}"; do
  SERVER_PID=""
  start_server "${MK}"
  trap 'stop_server "${SERVER_PID}"' EXIT

  BASE_URL="${BASE_URLS[${MK}]}"
  MODEL="${MODEL_NAMES[${MK}]}"
  for PS in "${PROMPT_STRATS[@]}"; do
    for HC in "${HISTORY_CONDS[@]}"; do
      for SW in "${SWITCH_CONDS[@]}"; do
        i=0
        for P in "${PERSONAS[@]}"; do
          i=$((i + 1))
          done_n=$((done_n + 1))
          SEED=$((1000 + i))
          PID_NAME="$(basename "${P}" .json)"
          SUBJECT="LLM_${MK}_${PID_NAME}_${SW}_${HC}_${PS}"
          RAW_DIR="${BATCH_ROOT}/sessions/raw/${PS}/${HC}/${MK}/${SW}"
          PARSED_DIR="${BATCH_ROOT}/sessions/parsed/${PS}/${HC}/${MK}/${SW}"
          mkdir -p "${RAW_DIR}" "${PARSED_DIR}"
          OUT_PARSED="${PARSED_DIR}/${SUBJECT}.csv"
          if [[ "${SKIP_EXISTING_SESSIONS}" == "1" && -f "${OUT_PARSED}" ]]; then
            echo "[full ${done_n}/${total}] skip existing session=${SUBJECT}"
            continue
          fi
          echo "[full ${done_n}/${total}] batch=${BATCH_ID} prompt=${PS} burden_hint=${BURDEN_AFFECT_HINT} heart_pred=${PREDICT_HEART_SPEEDUP} history=${HC} model=${MK} switch=${SW} persona=${PID_NAME}"
          BURDEN_HINT_ARGS=()
          if [[ "${BURDEN_AFFECT_HINT}" == "1" ]]; then
            BURDEN_HINT_ARGS=(--burden-affect-hint)
          fi
          HEART_PRED_ARGS=()
          if [[ "${PREDICT_HEART_SPEEDUP}" == "0" ]]; then
            HEART_PRED_ARGS=(--no-predict-heart-speedup)
          fi
          TOTAL_TRIALS_ARGS=()
          if [[ -n "${TOTAL_TRIALS}" ]]; then
            TOTAL_TRIALS_ARGS=(--total-trials "${TOTAL_TRIALS}")
          fi
          "${PYTHON_BIN}" -m code.experiment.run_session \
            --base-url "${BASE_URL}" \
            --model "${MODEL}" \
            --persona "${P}" \
            --switch-condition "${SW}" \
            --segment-seed "${SEED}" \
            --iti-seed "${SEED}" \
            --history-policy "${HC}" \
            --history-window-trials "${HISTORY_WINDOW_TRIALS}" \
            --batch-id "${BATCH_ID}" \
            --prompt-strategy "${PS}" \
            "${BURDEN_HINT_ARGS[@]}" \
            "${HEART_PRED_ARGS[@]}" \
            "${TOTAL_TRIALS_ARGS[@]}" \
            --persona-prompt-profile "${PERSONA_PROMPT_PROFILE}" \
            --temperature "${TEMPERATURE}" \
            --top-p "${TOP_P}" \
            --max-tokens "${MAX_TOKENS}" \
            --subject "${SUBJECT}" \
            --out-raw "${RAW_DIR}/${SUBJECT}.json" \
            --out-parsed "${PARSED_DIR}/${SUBJECT}.csv" \
            --log-dir "${LOG_DIR}"
        done
      done
    done
  done

  stop_server "${SERVER_PID}"
  SERVER_PID=""
  trap - EXIT
done

echo "[full] running schema audit and session diagnostics"
shopt -s globstar nullglob
ALL_CSVS=("${BATCH_ROOT}/sessions/parsed"/**/*.csv)
if (( ${#ALL_CSVS[@]} > 0 )); then
  "${PYTHON_BIN}" -m code.analysis.audit_schema "${ALL_CSVS[@]}" \
    --log-dir "${LOG_DIR}"
fi

for PS in "${PROMPT_STRATS[@]}"; do
  for HC in "${HISTORY_CONDS[@]}"; do
    CSVS=("${BATCH_ROOT}/sessions/parsed/${PS}/${HC}"/**/*.csv)
    if (( ${#CSVS[@]} == 0 )); then
      continue
    fi
    "${PYTHON_BIN}" -m code.analysis.session_diagnostics "${CSVS[@]}" \
      --out "${BATCH_ROOT}/diagnostics/${PS}/${HC}/session_diagnostics.csv" \
      --log-dir "${LOG_DIR}"
  done
done

echo "[full] done batch=${BATCH_ID}"
