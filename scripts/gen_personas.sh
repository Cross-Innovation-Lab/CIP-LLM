#!/usr/bin/env bash
# Generate N persona dossiers under data/persona/.
#
# Usage:
#   scripts/gen_personas.sh [N=20] [SEED_BASE=20260419000]
#
# Optional env (stratified trait_anxiety bands; remainder = moderate):
#   N_LOW=25 N_HIGH=25
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
N="${1:-20}"
SEED_BASE="${2:-20260419000}"
N_LOW="${N_LOW:-0}"
N_HIGH="${N_HIGH:-0}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

extra_args=()
if [[ "${N_LOW}" != "0" || "${N_HIGH}" != "0" ]]; then
  extra_args+=(--n-low "${N_LOW}" --n-high "${N_HIGH}")
fi

cd "${ROOT}"
"${PYTHON_BIN}" -m code.persona.generate \
  --n "${N}" \
  --seed-base "${SEED_BASE}" \
  --out-dir "${ROOT}/data/persona" \
  --log-dir "${ROOT}/outs/logs" \
  "${extra_args[@]}"
