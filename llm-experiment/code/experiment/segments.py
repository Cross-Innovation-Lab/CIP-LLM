"""Segment sequence builder.

Given an `assigned_switch_condition` in {10-trial, 20-trial, 30-trial, 40-trial} and a
random seed, produce the trial schedule (length depends on switch layout
or optional ``total_trials`` override):

- segment_index, segment_label, segment_prob_A_minus7
- per-trial cue (TRIANGLE or SQUARE)
- per-trial outcome (0 or -7) — sampled with the cue-specific probability

Design per documents/experimentProtocol.md §2:
- 3 probability environments: 100:0, 80:20, 20:80 (P(-7):P(0))
- Cycle order is fixed (100:0 → 80:20 → 20:80) and always starts at 100:0.
- A stable cue↔high-burden mapping is sampled once per session (50/50).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Environment name → P(outcome == -7 | "high-burden cue").
ENVS = [("Env100_0", 1.0), ("Env80_20", 0.8), ("Env20_80", 0.2)]

SEGMENT_LAYOUT = {
    "10-trial": {"seg_len": 10, "n_segments": 12},  # 3 envs × 4 loops
    "20-trial": {"seg_len": 20, "n_segments": 6},   # 3 envs × 2 loops
    "30-trial": {"seg_len": 30, "n_segments": 3},   # 3 envs × 1 loop = 90 trials
    "40-trial": {"seg_len": 40, "n_segments": 3},   # 3 envs × 1 loop
}


@dataclass
class Trial:
    trial_overall: int
    segment_index: int
    segment_label: str
    segment_prob_A_minus7: float
    trial_in_segment: int
    cue: str  # "TRIANGLE" or "SQUARE"
    outcome: int  # 0 or -7
    calc_start_num: int
    calc_rule: str  # "subtract_7" or "subtract_0"
    iti_dur: float


def _resolve_n_segments(switch_condition: str, total_trials: int | None) -> int:
    layout = SEGMENT_LAYOUT[switch_condition]
    seg_len = layout["seg_len"]
    if total_trials is None:
        return layout["n_segments"]
    if total_trials % seg_len != 0:
        raise ValueError(
            f"total_trials={total_trials} not divisible by seg_len={seg_len} "
            f"for {switch_condition}"
        )
    return total_trials // seg_len


def _build_segments(
    switch_condition: str,
    *,
    n_segments: int | None = None,
) -> list[tuple[int, str, float]]:
    """Return ordered list of (segment_index, segment_label, prob_-7_under_highcue)."""
    if switch_condition not in SEGMENT_LAYOUT:
        raise ValueError(f"unknown switch_condition: {switch_condition}")
    layout = SEGMENT_LAYOUT[switch_condition]
    n = n_segments if n_segments is not None else layout["n_segments"]
    segments: list[tuple[int, str, float]] = []
    for i in range(n):
        env_idx = i % 3
        label, prob = ENVS[env_idx]
        segments.append((i + 1, label, prob))
    return segments


def build_schedule(
    switch_condition: str,
    segment_seed: int,
    iti_seed: int | None = None,
    total_trials: int | None = None,
) -> tuple[list[Trial], dict]:
    """Build the trial schedule for a subject.

    Returns (trials, meta). `meta` records the cue mapping and phase.
    ``total_trials`` overrides the default length from ``SEGMENT_LAYOUT`` when
    divisible by the condition's segment length (e.g. 30-trial with 120 → 4 segments).
    """
    rng = np.random.default_rng(segment_seed)
    iti_rng = np.random.default_rng(iti_seed if iti_seed is not None else segment_seed + 1)

    layout = SEGMENT_LAYOUT[switch_condition]
    seg_len = layout["seg_len"]
    n_segments = _resolve_n_segments(switch_condition, total_trials)

    # Cue mapping: which cue is "high-burden predictive"
    high_burden_cue = "SQUARE" if rng.random() < 0.5 else "TRIANGLE"
    low_burden_cue = "TRIANGLE" if high_burden_cue == "SQUARE" else "SQUARE"

    segments = _build_segments(switch_condition, n_segments=n_segments)
    trials: list[Trial] = []
    trial_overall = 0
    for seg_idx, label, prob_high in segments:
        # Balance cue presentation within the segment (half+half) but random order.
        n_high = seg_len // 2
        n_low = seg_len - n_high
        cues = [high_burden_cue] * n_high + [low_burden_cue] * n_low
        rng.shuffle(cues)
        for tin_seg, cue in enumerate(cues, start=1):
            trial_overall += 1
            if cue == high_burden_cue:
                p_minus7 = prob_high
            else:
                p_minus7 = 1.0 - prob_high
            outcome = -7 if rng.random() < p_minus7 else 0
            calc_start_num = int(rng.integers(100, 1000))
            calc_rule = "subtract_7" if outcome == -7 else "subtract_0"
            iti_dur = float(round(iti_rng.uniform(1.0, 2.0), 3))
            trials.append(
                Trial(
                    trial_overall=trial_overall,
                    segment_index=seg_idx,
                    segment_label=label,
                    segment_prob_A_minus7=prob_high,
                    trial_in_segment=tin_seg,
                    cue=cue,
                    outcome=outcome,
                    calc_start_num=calc_start_num,
                    calc_rule=calc_rule,
                    iti_dur=iti_dur,
                )
            )
    meta = {
        "switch_condition": switch_condition,
        "segment_seed": int(segment_seed),
        "iti_seed": int(iti_seed) if iti_seed is not None else int(segment_seed + 1),
        "high_burden_cue": high_burden_cue,
        "low_burden_cue": low_burden_cue,
        "start_phase_env_idx": (
            int(next(i for i, env in enumerate(ENVS) if env[0] == segments[0][1]))
            if segments
            else 0
        ),
        "n_trials": len(trials),
        "total_trials": len(trials),
        "n_segments": n_segments,
        "seg_len": seg_len,
    }
    return trials, meta
