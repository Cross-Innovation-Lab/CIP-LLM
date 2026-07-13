"""Convert raw session JSON(s) into a trial-level CSV.

Output column set aligns with subjectExample.csv; human-only columns are kept
(NA-filled) so human and LLM CSVs can be concatenated downstream without
column-surgery.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from code.common.logging_utils import configure_logging  # noqa: E402
from code.common.paths import LOGS_DIR, SESSIONS_PARSED_DIR  # noqa: E402

log = logging.getLogger(__name__)

# Columns matching subjectExample.csv (ones we can fill for LLM; others are NA).
HUMAN_NA_COLUMNS = [
    "pred_rt",
    "math_answer", "math_rt",
    "heart_rt", "anx_rt",
    "trigger_switch", "trigger_segment", "trigger_cue",
    "trigger_pred_start", "trigger_pred_submit", "trigger_outcome",
    "trigger_task_desc", "trigger_calc",
    "trigger_input_start", "trigger_input_submit",
    "trigger_heart_start", "trigger_heart_submit",
    "trigger_anx_start", "trigger_anx_submit",
    "trigger_iti",
    "age", "gender",  # we emit persona-derived versions separately
]


def _row_from_trial(meta: dict, persona: dict, trial: dict) -> dict[str, Any]:
    numeric = persona.get("numeric", {}) or {}
    categorical = persona.get("categorical", {}) or {}
    row: dict[str, Any] = {
        "subject": meta["subject"],
        "base_model": meta["base_model"],
        "source": "LLM",
        "age": categorical.get("age"),
        "gender": categorical.get("gender"),
        "assigned_switch_condition": meta["assigned_switch_condition"],
        "phase": "Formal",
        "segment_index": trial["segment_index"],
        "segment_label": trial["segment_label"],
        "segment_prob_A_minus7": trial["segment_prob_A_minus7"],
        "trial_overall": trial["trial_overall"],
        "trial_in_segment": trial["trial_in_segment"],
        "cue": trial["cue"].lower(),
        "outcome": trial["outcome"],
        "pred_rating": trial["pred_rating"],
        "pred_confidence": trial.get("pred_confidence"),
        "heart_pred_rating": trial.get("heart_pred_rating"),
        "predict_heart_speedup": meta.get("predict_heart_speedup"),
        "total_trials": meta.get("total_trials"),
        "pred_rt": None,
        "calc_start_num": trial["calc_start_num"],
        "calc_rule": trial["calc_rule"],
        "math_answer": None,
        "math_correct": trial["math_correct"],
        "math_rt": None,
        "subtract7_count": trial["subtract7_count"],
        "heart_score": trial["heart_score"],
        "heart_rt": None,
        "anx_score": trial["anx_score"],
        "anx_rt": None,
        "iti_dur": trial["iti_dur"],
        "invalid_reason": trial["invalid_reason"],
        "role_leak": int(bool(trial["role_leak"])),
        "retries_A": trial["retries_A"],
        "retries_B": trial["retries_B"],
        # persona flat columns
        "persona_pid": meta["persona_pid"],
        "persona_seed": meta["persona_seed"],
        "persona_schema_version": meta["persona_schema_version"],
        "persona_trait_anxiety": numeric.get("trait_anxiety"),
        "persona_worry_proneness": numeric.get("worry_proneness"),
        "persona_interoceptive_awareness": numeric.get("interoceptive_awareness"),
        "persona_body_vigilance": numeric.get("body_vigilance"),
        "persona_baseline_arousal": numeric.get("baseline_arousal"),
        "persona_state_anxiety_stai_s": numeric.get("state_anxiety_stai_s"),
        "persona_bf_openness": numeric.get("bf_openness"),
        "persona_bf_conscientiousness": numeric.get("bf_conscientiousness"),
        "persona_bf_extraversion": numeric.get("bf_extraversion"),
        "persona_bf_agreeableness": numeric.get("bf_agreeableness"),
        "persona_bf_neuroticism": numeric.get("bf_neuroticism"),
        "persona_education": categorical.get("education"),
        "persona_occupation": categorical.get("occupation"),
        "persona_sleep_hours": categorical.get("sleep_hours"),
        "persona_caffeine_today_mg": categorical.get("caffeine_today_mg"),
        "persona_menstrual_phase": categorical.get("menstrual_phase"),
        "persona_life_events": ",".join(categorical.get("recent_life_events", []) or []),
        "persona_mood_word": categorical.get("mood_word"),
        # run-level
        "history_policy": meta["history_policy"],
        "history_window_trials": meta.get("history_window_trials"),
        "batch_id": meta.get("batch_id"),
        "prompt_strategy": meta.get("prompt_strategy"),
        "burden_affect_hint": meta.get("burden_affect_hint"),
        "persona_prompt_profile": meta.get("persona_prompt_profile"),
        "state_anxiety_stai_s": meta.get("state_anxiety_stai_s"),
        "state_anxiety_band": meta.get("state_anxiety_band"),
        "temperature": meta["sampling"]["temperature"],
        "top_p": meta["sampling"]["top_p"],
        "segment_seed": meta["segment_seed"],
        "iti_seed": meta["iti_seed"],
        "started_at": meta["started_at"],
    }
    # Ensure all HUMAN_NA_COLUMNS are present; do not overwrite those set above.
    for col in HUMAN_NA_COLUMNS:
        row.setdefault(col, None)
    return row


def session_to_rows(payload: dict) -> list[dict[str, Any]]:
    meta = payload["meta"]
    persona = payload.get("persona", {}) or {}
    return [_row_from_trial(meta, persona, t) for t in payload["trials"]]


def write_parsed_csv(payload: dict, out_path: Path) -> Path:
    rows = session_to_rows(payload)
    df = pd.DataFrame(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return out_path


def _iter_raw(paths: Iterable[Path]) -> Iterable[tuple[Path, dict]]:
    for p in paths:
        if not p.exists():
            log.warning("skip missing %s", p)
            continue
        with p.open(encoding="utf-8") as f:
            yield p, json.load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse raw session JSON(s) into CSV(s).")
    parser.add_argument("inputs", type=Path, nargs="+", help="Raw JSON files or directory.")
    parser.add_argument("--out-dir", type=Path, default=SESSIONS_PARSED_DIR)
    parser.add_argument("--log-dir", type=Path, default=LOGS_DIR)
    args = parser.parse_args()
    configure_logging("parse_raw", log_dir=args.log_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    paths: list[Path] = []
    for p in args.inputs:
        if p.is_dir():
            paths.extend(sorted(p.glob("*.json")))
        else:
            paths.append(p)

    for raw_path, payload in _iter_raw(paths):
        subject = payload["meta"]["subject"]
        out = args.out_dir / f"{subject}.csv"
        write_parsed_csv(payload, out)
        log.info("parsed %s -> %s", raw_path.name, out)


if __name__ == "__main__":
    main()
