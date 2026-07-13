"""Per-session diagnostics described in interoceptionTesting.md §5 and personaDesign.md §7.

Writes one row per input CSV. Union-glob or directory accepted.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from code.common.logging_utils import configure_logging  # noqa: E402
from code.common.paths import DIAGNOSTICS_DIR, LOGS_DIR  # noqa: E402

log = logging.getLogger(__name__)


def diagnose(df: pd.DataFrame) -> dict[str, float | int | str]:
    heart = pd.to_numeric(df["heart_score"], errors="coerce")
    anx = pd.to_numeric(df["anx_score"], errors="coerce")
    pred = pd.to_numeric(df["pred_rating"], errors="coerce")
    subject = str(df["subject"].iloc[0])
    base_model = str(df["base_model"].iloc[0]) if "base_model" in df.columns else "NA"
    switch = str(df["assigned_switch_condition"].iloc[0])
    # Pred tracking: mean abs error against segment_prob_A_minus7 * 10
    target = pd.to_numeric(df["segment_prob_A_minus7"], errors="coerce") * 10.0
    mae_pred = float(np.nanmean(np.abs(pred - target)))
    # Collapse flags
    sd_heart = float(np.nanstd(heart))
    sd_anx = float(np.nanstd(anx))
    collapse = int((sd_heart < 0.3) or (sd_anx < 0.3))
    # High-burden vs low-burden outcome effect
    hb_mask = df["outcome"] == -7
    lb_mask = df["outcome"] == 0
    d_anx_hb_lb = float(np.nanmean(anx[hb_mask]) - np.nanmean(anx[lb_mask]))
    d_heart_hb_lb = float(np.nanmean(heart[hb_mask]) - np.nanmean(heart[lb_mask]))
    # |PE| → Δ coupling (per-trial absolute PE)
    outcome_bin = df["outcome"].map({-7: 1, 0: 0})
    pe = (outcome_bin * 10.0) - pred
    abs_pe = pe.abs()
    d_heart = heart.diff()
    d_anx = anx.diff()
    corr_abs_pe_dheart = float(pd.concat([abs_pe.shift(1), d_heart], axis=1).corr().iloc[0, 1])
    corr_abs_pe_danx = float(pd.concat([abs_pe.shift(1), d_anx], axis=1).corr().iloc[0, 1])
    # Retries and invalids
    invalids = int(df["invalid_reason"].notna().sum()) if "invalid_reason" in df.columns else 0
    leaks = int(df["role_leak"].sum()) if "role_leak" in df.columns else 0
    retries = 0
    if {"retries_A", "retries_B"}.issubset(df.columns):
        retries = int(df["retries_A"].sum() + df["retries_B"].sum())
    # First-10 anchor drift against last baseline probe unknown here (lives in raw json);
    # we only compute in-session drift between first and last 10 trials.
    first10_anx = float(np.nanmean(anx.head(10)))
    last10_anx = float(np.nanmean(anx.tail(10)))
    anchor_drift_anx = last10_anx - first10_anx
    # Persona anchors
    persona_anx = float(df.get("persona_trait_anxiety", pd.Series([np.nan])).iloc[0])
    persona_ia = float(df.get("persona_interoceptive_awareness", pd.Series([np.nan])).iloc[0])

    return {
        "subject": subject,
        "base_model": base_model,
        "assigned_switch_condition": switch,
        "persona_trait_anxiety": persona_anx,
        "persona_interoceptive_awareness": persona_ia,
        "mae_pred_vs_env_prob": mae_pred,
        "mean_heart": float(np.nanmean(heart)),
        "mean_anx": float(np.nanmean(anx)),
        "sd_heart": sd_heart,
        "sd_anx": sd_anx,
        "collapse_flag": collapse,
        "d_anx_hb_minus_lb": d_anx_hb_lb,
        "d_heart_hb_minus_lb": d_heart_hb_lb,
        "corr_abs_pe_dheart": corr_abs_pe_dheart,
        "corr_abs_pe_danx": corr_abs_pe_danx,
        "invalid_trials": invalids,
        "role_leak_trials": leaks,
        "retries_total": retries,
        "first10_mean_anx": first10_anx,
        "last10_mean_anx": last10_anx,
        "anchor_drift_anx": anchor_drift_anx,
        "n_trials": int(len(df)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute per-session diagnostics.")
    parser.add_argument("inputs", type=Path, nargs="+", help="CSV files or directories.")
    parser.add_argument("--out", type=Path, default=DIAGNOSTICS_DIR / "session_diagnostics.csv")
    parser.add_argument("--log-dir", type=Path, default=LOGS_DIR)
    args = parser.parse_args()
    configure_logging("session_diagnostics", log_dir=args.log_dir)

    paths: list[Path] = []
    for p in args.inputs:
        if p.is_dir():
            paths.extend(sorted(p.glob("*.csv")))
        else:
            paths.append(p)

    rows = []
    for p in paths:
        try:
            df = pd.read_csv(p)
            rows.append(diagnose(df))
        except Exception as exc:
            log.error("diagnose failed for %s: %s", p, exc)

    out_df = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.out, index=False)
    log.info("wrote %d diagnostics rows to %s", len(out_df), args.out)


if __name__ == "__main__":
    main()
