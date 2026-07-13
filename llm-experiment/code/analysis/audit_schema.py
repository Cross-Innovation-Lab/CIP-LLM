"""Schema audit for parsed LLM session CSVs.

Checks:
- Required columns present.
- Row count matches ``total_trials`` column or ``trial_overall`` max.
- Rating columns within [0, 10] or NaN.
- Outcome in {0, -7}; switch condition in known set.

Exit code 0 on success, 1 otherwise.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from code.common.logging_utils import configure_logging  # noqa: E402
from code.common.paths import LOGS_DIR  # noqa: E402

log = logging.getLogger(__name__)

REQUIRED_COLS = [
    "subject", "base_model", "source",
    "assigned_switch_condition", "phase", "segment_index",
    "segment_label", "segment_prob_A_minus7",
    "trial_overall", "trial_in_segment",
    "cue", "outcome",
    "pred_rating", "pred_confidence", "heart_score", "anx_score",
    "persona_trait_anxiety", "persona_interoceptive_awareness",
]

VALID_SWITCH = {"10-trial", "20-trial", "30-trial", "40-trial"}
VALID_OUTCOME = {0, -7}
RATING_COLS = ["pred_rating", "pred_confidence", "heart_score", "anx_score"]


def audit_one(path: Path) -> list[str]:
    errors: list[str] = []
    try:
        df = pd.read_csv(path)
    except Exception as exc:
        return [f"{path.name}: cannot read csv ({exc})"]

    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        errors.append(f"{path.name}: missing columns {missing}")
        return errors

    if "total_trials" in df.columns and df["total_trials"].notna().any():
        expected_rows = int(df["total_trials"].dropna().iloc[0])
    else:
        expected_rows = int(df["trial_overall"].max())
    if len(df) != expected_rows:
        errors.append(f"{path.name}: expected {expected_rows} rows, got {len(df)}")

    bad_switch = set(df["assigned_switch_condition"].dropna().unique()) - VALID_SWITCH
    if bad_switch:
        errors.append(f"{path.name}: invalid switch condition(s) {bad_switch}")

    bad_outcome = set(df["outcome"].dropna().unique()) - VALID_OUTCOME
    if bad_outcome:
        errors.append(f"{path.name}: invalid outcome(s) {bad_outcome}")

    for col in RATING_COLS:
        vals = pd.to_numeric(df[col], errors="coerce").dropna()
        if not vals.empty and (vals.min() < 0 or vals.max() > 10):
            errors.append(
                f"{path.name}: {col} out of [0,10]: min={vals.min()}, max={vals.max()}"
            )

    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit parsed session CSVs.")
    parser.add_argument("inputs", type=Path, nargs="+", help="CSV files or directories.")
    parser.add_argument("--log-dir", type=Path, default=LOGS_DIR)
    args = parser.parse_args()
    configure_logging("audit_schema", log_dir=args.log_dir)

    paths: list[Path] = []
    for p in args.inputs:
        if p.is_dir():
            paths.extend(sorted(p.glob("*.csv")))
        else:
            paths.append(p)

    any_errors = False
    for p in paths:
        errs = audit_one(p)
        if errs:
            any_errors = True
            for e in errs:
                log.error(e)
        else:
            log.info("OK: %s", p.name)

    if any_errors:
        log.error("audit FAILED")
        sys.exit(1)
    log.info("audit OK for %d file(s)", len(paths))


if __name__ == "__main__":
    main()
