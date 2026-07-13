#!/usr/bin/env bash
# Verify persona pool: uniqueness + STAI distribution summary.
#
# Usage:
#   scripts/verify_persona_pool.sh
#   EXPECTED_COUNT=1000 scripts/verify_persona_pool.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
EXPECTED_COUNT="${EXPECTED_COUNT:-1000}"

cd "${ROOT}"
args=()
if [[ -n "${EXPECTED_COUNT}" ]]; then
  args+=(--expected-count "${EXPECTED_COUNT}")
fi

"${PYTHON_BIN}" -m code.persona.verify_pool \
  --log-dir "${ROOT}/outs/logs" \
  "${args[@]}"
