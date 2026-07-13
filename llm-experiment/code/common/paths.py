"""Project-wide directory paths. All absolute, resolved from the repo root."""
from __future__ import annotations

from pathlib import Path

ROOT: Path = Path(__file__).resolve().parents[2]

CODE_DIR: Path = ROOT / "code"
SCRIPTS_DIR: Path = ROOT / "scripts"
DOCS_DIR: Path = ROOT / "documents"

DATA_DIR: Path = ROOT / "data"
PERSONA_DIR: Path = DATA_DIR / "persona"

RESULTS_DIR: Path = ROOT / "results"
SESSIONS_RAW_DIR: Path = RESULTS_DIR / "sessions" / "raw"
SESSIONS_PARSED_DIR: Path = RESULTS_DIR / "sessions" / "parsed"
DIAGNOSTICS_DIR: Path = RESULTS_DIR / "diagnostics"

OUTS_DIR: Path = ROOT / "outs"
LOGS_DIR: Path = OUTS_DIR / "logs"


def ensure_dirs() -> None:
    for d in (
        PERSONA_DIR,
        SESSIONS_RAW_DIR,
        SESSIONS_PARSED_DIR,
        DIAGNOSTICS_DIR,
        LOGS_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)
