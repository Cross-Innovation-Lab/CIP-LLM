#!/usr/bin/env bash
# Extend data/persona/ pool to TARGET count (default 1000).
#
# Usage:
#   scripts/gen_personas_to_1000.sh
#   TARGET=1000 scripts/gen_personas_to_1000.sh
#
# Picks up after the highest existing pid; does not overwrite existing files.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PERSONA_DIR="${ROOT}/data/persona"
TARGET="${TARGET:-1000}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

shopt -s nullglob
files=("${PERSONA_DIR}"/P*.json)
EXISTING="${#files[@]}"

if (( EXISTING >= TARGET )); then
  echo "persona pool already has ${EXISTING} files (target=${TARGET}); nothing to do"
  exit 0
fi

NEED=$((TARGET - EXISTING))

if (( EXISTING == 0 )); then
  SEED_BASE=20260419000
else
  max_id=0
  for f in "${files[@]}"; do
    pid_num="${f##*/}"
    pid_num="${pid_num%.json}"
    pid_num="${pid_num#P}"
    if (( pid_num > max_id )); then
      max_id="${pid_num}"
    fi
  done
  SEED_BASE="${max_id}"
fi

echo "existing=${EXISTING} target=${TARGET} need=${NEED} seed_base=${SEED_BASE}"
echo "new pid range: P$((SEED_BASE + 1)) .. P$((SEED_BASE + NEED))"

PYTHON_BIN="${PYTHON_BIN}" bash "${ROOT}/scripts/gen_personas.sh" "${NEED}" "${SEED_BASE}"

final_count=$(find "${PERSONA_DIR}" -maxdepth 1 -name 'P*.json' | wc -l)
echo "done: persona count=${final_count}"
