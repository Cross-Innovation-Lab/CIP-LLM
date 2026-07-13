"""Session runner: drive one LLM through 120 trials.

Flow per trial:
    1. Build prompt_A (cue + Q1) and call the LLM → parse PRED.
    2. Build prompt_B (outcome + calc + Q2 + Q3) and call the LLM → parse CALC / HEART / ANX.
    3. Append turns to history and persist a per-trial record.
    4. On parse failure, retry up to N times (fresh call, same inputs); after
       exhausting retries, record NaN and mark `invalid_reason`.

Input: a persona JSON (from code.persona.generate), a switch condition,
seeds, and client configuration.

Output:
    - `results/sessions/raw/<subject>.json`: full conversation + parsed trials + meta.
    - optional `results/sessions/parsed/<subject>.csv`: see code.analysis.parse_raw.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

# Enable both `python code/experiment/run_session.py` and `python -m code.experiment.run_session`.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from code.analysis.parse_raw import write_parsed_csv  # noqa: E402
from code.common.logging_utils import configure_logging  # noqa: E402
from code.common.paths import (  # noqa: E402
    LOGS_DIR,
    SESSIONS_PARSED_DIR,
    SESSIONS_RAW_DIR,
    ensure_dirs,
)
from code.experiment.client import LLMClient, SamplingParams  # noqa: E402
from code.experiment.history import DEFAULT_WINDOW_TRIALS, ConversationHistory, TrialRecord  # noqa: E402
from code.experiment.parser import (  # noqa: E402
    detect_role_leak,
    parse_baseline,
    parse_outcome_reply,
    parse_prediction,
)
from code.experiment.prompts import (  # noqa: E402
    BASELINE_PROBE_PROMPT,
    PromptStrategy,
    build_system_prompt,
    trial_prompt_A,
    trial_prompt_B,
)
from code.experiment.segments import Trial, build_schedule  # noqa: E402
from code.persona.renderer import (  # noqa: E402
    PersonaPromptProfile,
    render_prompt_dossier_from_payload,
)

log = logging.getLogger(__name__)


@dataclass
class TrialResult:
    trial_overall: int
    segment_index: int
    segment_label: str
    segment_prob_A_minus7: float
    trial_in_segment: int
    cue: str
    outcome: int
    calc_start_num: int
    calc_rule: str
    iti_dur: float
    pred_rating: float | None
    pred_confidence: float | None
    heart_pred_rating: float | None
    heart_score: float | None
    anx_score: float | None
    math_correct: int | None
    subtract7_count: int | None
    calc_seq: list[int] | None
    raw_prediction: str
    raw_outcome_reply: str
    retries_A: int
    retries_B: int
    role_leak: bool
    invalid_reason: str | None

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d


@dataclass
class SessionMeta:
    subject: str
    base_model: str
    base_url: str
    assigned_switch_condition: str
    persona_pid: str
    persona_seed: int
    persona_schema_version: str
    segment_seed: int
    iti_seed: int
    history_policy: str
    history_window_trials: int
    batch_id: str | None
    sampling: dict
    schedule_meta: dict
    prompt_strategy: str
    burden_affect_hint: bool
    predict_heart_speedup: bool
    total_trials: int | None
    persona_prompt_profile: str
    state_anxiety_stai_s: int
    state_anxiety_band: str
    baseline_probe: dict | None
    started_at: str
    finished_at: str
    n_retries_total: int
    n_invalid_trials: int
    n_role_leak_trials: int
    out_raw: str
    out_parsed: str | None


def _load_persona(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def run_session(
    *,
    base_url: str,
    model: str,
    persona_path: Path,
    switch_condition: str,
    segment_seed: int,
    iti_seed: int | None,
    history_policy: str,
    history_window_trials: int,
    batch_id: str | None,
    temperature: float,
    top_p: float,
    max_tokens: int,
    prompt_strategy: PromptStrategy,
    burden_affect_hint: bool,
    predict_heart_speedup: bool,
    total_trials: int | None,
    persona_prompt_profile: PersonaPromptProfile,
    subject: str | None,
    out_raw: Path,
    out_parsed: Path | None,
    run_baseline_probe: bool,
    api_key: str = "EMPTY",
    timeout: float = 90.0,
    max_parse_retries: int = 2,
) -> Path:
    persona = _load_persona(persona_path)
    persona_pid = persona["pid"]
    subject = subject or f"LLM_{_short_model(model)}_{persona_pid}"
    ensure_dirs()
    out_raw.parent.mkdir(parents=True, exist_ok=True)

    trials, schedule_meta = build_schedule(
        switch_condition=switch_condition,
        segment_seed=segment_seed,
        iti_seed=iti_seed,
        total_trials=total_trials,
    )
    n_trials = len(trials)
    state_anxiety_stai_s = _resolve_state_anxiety_stai_s(persona)
    state_anxiety_band = _stai_band(state_anxiety_stai_s)
    system_prompt = build_system_prompt(
        dossier=render_prompt_dossier_from_payload(persona, profile=persona_prompt_profile),
        n_trials=n_trials,
        state_anxiety_stai_s=state_anxiety_stai_s,
        state_anxiety_band=state_anxiety_band,
        burden_affect_hint=burden_affect_hint,
        predict_heart_speedup=predict_heart_speedup,
    )
    history = ConversationHistory(
        policy=history_policy,
        system_prompt=system_prompt,
        window_trials=history_window_trials,
    )
    client = LLMClient(base_url=base_url, model=model, api_key=api_key, timeout=timeout)
    client.preflight_check()
    sampling = SamplingParams(temperature=temperature, top_p=top_p, max_tokens=max_tokens)

    started_at = datetime.utcnow().isoformat() + "Z"
    t0 = time.time()

    baseline_probe: dict | None = None
    if run_baseline_probe:
        baseline_probe = _run_baseline_probe(client, system_prompt, sampling)

    trial_results: list[TrialResult] = []
    n_retries_total = 0
    n_invalid = 0
    n_leak = 0

    for idx, trial in enumerate(trials, start=1):
        tr = _run_one_trial(
            trial=trial,
            n_total=n_trials,
            client=client,
            sampling=sampling,
            history=history,
            max_parse_retries=max_parse_retries,
            prompt_strategy=prompt_strategy,
            burden_affect_hint=burden_affect_hint,
            predict_heart_speedup=predict_heart_speedup,
            state_anxiety_stai_s=state_anxiety_stai_s,
            state_anxiety_band=state_anxiety_band,
        )
        trial_results.append(tr)
        n_retries_total += tr.retries_A + tr.retries_B
        if tr.invalid_reason:
            n_invalid += 1
        if tr.role_leak:
            n_leak += 1
        if idx % 10 == 0:
            log.info(
                "  trial %d/%d pred=%.2f heart=%s anx=%s retries=%d+%d",
                idx, n_trials,
                tr.pred_rating if tr.pred_rating is not None else float("nan"),
                tr.heart_score, tr.anx_score, tr.retries_A, tr.retries_B,
            )

    finished_at = datetime.utcnow().isoformat() + "Z"
    elapsed = time.time() - t0
    log.info("session %s done in %.1fs (%d invalid, %d leak)", subject, elapsed, n_invalid, n_leak)

    meta = SessionMeta(
        subject=subject,
        base_model=model,
        base_url=base_url,
        assigned_switch_condition=switch_condition,
        persona_pid=persona_pid,
        persona_seed=int(persona["seed"]),
        persona_schema_version=persona.get("schema_version", "unknown"),
        segment_seed=int(segment_seed),
        iti_seed=int(iti_seed) if iti_seed is not None else int(segment_seed + 1),
        history_policy=history_policy,
        history_window_trials=history.window_trials,
        batch_id=batch_id,
        sampling=asdict(sampling),
        schedule_meta=schedule_meta,
        prompt_strategy=prompt_strategy,
        burden_affect_hint=burden_affect_hint,
        predict_heart_speedup=predict_heart_speedup,
        total_trials=schedule_meta.get("total_trials"),
        persona_prompt_profile=persona_prompt_profile,
        state_anxiety_stai_s=state_anxiety_stai_s,
        state_anxiety_band=state_anxiety_band,
        baseline_probe=baseline_probe,
        started_at=started_at,
        finished_at=finished_at,
        n_retries_total=n_retries_total,
        n_invalid_trials=n_invalid,
        n_role_leak_trials=n_leak,
        out_raw=str(out_raw),
        out_parsed=str(out_parsed) if out_parsed is not None else None,
    )
    payload = {
        "meta": asdict(meta),
        "persona": persona,
        "system_prompt": system_prompt,
        "conversation": history.full_messages,
        "trials": [t.as_dict() for t in trial_results],
    }
    with out_raw.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    log.info("wrote raw session json to %s", out_raw)

    if out_parsed is not None:
        out_parsed.parent.mkdir(parents=True, exist_ok=True)
        write_parsed_csv(payload, out_parsed)
        log.info("wrote parsed csv to %s", out_parsed)

    return out_raw


def _short_model(model: str) -> str:
    """Shortened model name for the `subject` id."""
    m = model.lower()
    for key, short in (
        ("gemma", "gemma"),
        ("glm", "glm"),
        ("qwen", "qwen"),
    ):
        if key in m:
            return short
    return m.split("/")[-1].split("-")[0]


def _stai_band(score: int) -> str:
    if score <= 37:
        return "low"
    if score <= 44:
        return "moderate"
    return "high"


def _resolve_state_anxiety_stai_s(persona: dict) -> int:
    numeric = (persona.get("numeric", {}) or {})
    raw = numeric.get("state_anxiety_stai_s")
    if isinstance(raw, (int, float)):
        return int(max(20, min(80, round(float(raw)))))
    # Backward compatibility for old persona schema: derive from 1-10 anchors.
    baseline = float(numeric.get("baseline_arousal", 5.5))
    trait = float(numeric.get("trait_anxiety", baseline))
    anchor = max(1.0, min(10.0, 0.6 * baseline + 0.4 * trait))
    return int(round(20 + (anchor - 1.0) * (60.0 / 9.0)))


def _run_baseline_probe(
    client: LLMClient,
    system_prompt: str,
    sampling: SamplingParams,
) -> dict:
    msgs = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": BASELINE_PROBE_PROMPT},
    ]
    raw = client.chat(msgs, params=sampling)
    parsed = parse_baseline(raw)
    return {
        "raw": raw,
        "heart": parsed.heart,
        "anx": parsed.anx,
        "noticing": parsed.noticing,
        "speed_detect": parsed.speed_detect,
        "bother": parsed.bother,
    }


def _run_one_trial(
    *,
    trial: Trial,
    n_total: int,
    client: LLMClient,
    sampling: SamplingParams,
    history: ConversationHistory,
    max_parse_retries: int,
    prompt_strategy: PromptStrategy,
    burden_affect_hint: bool,
    predict_heart_speedup: bool,
    state_anxiety_stai_s: int,
    state_anxiety_band: str,
) -> TrialResult:
    # --- Turn A ---
    prompt_a = trial_prompt_A(trial, n_total, predict_heart_speedup=predict_heart_speedup)
    msgs_a = [*history.messages_for_next_call(), {"role": "user", "content": prompt_a}]
    retries_a = 0
    raw_a: str = ""
    pred_rating: float | None = None
    pred_confidence: float | None = None
    heart_pred_rating: float | None = None
    for attempt in range(max_parse_retries + 1):
        raw_a = client.chat(msgs_a, params=sampling)
        parsed = parse_prediction(raw_a, require_heart_pred=predict_heart_speedup)
        pred_ok = parsed.pred_rating is not None and parsed.pred_confidence is not None
        heart_ok = not predict_heart_speedup or parsed.heart_pred_rating is not None
        if pred_ok and heart_ok:
            pred_rating = parsed.pred_rating
            pred_confidence = parsed.pred_confidence
            heart_pred_rating = parsed.heart_pred_rating
            break
        retries_a += 1
        log.warning("trial %d: PRED/CONF parse failed (attempt %d); raw=%r", trial.trial_overall, attempt + 1, raw_a[:120])

    history.append_turn("user", prompt_a)
    history.append_turn("assistant", raw_a)

    # --- Turn B ---
    prompt_b = trial_prompt_B(
        trial,
        prompt_strategy=prompt_strategy,
        burden_affect_hint=burden_affect_hint,
        state_anxiety_stai_s=state_anxiety_stai_s,
        state_anxiety_band=state_anxiety_band,
    )
    msgs_b = [*history.messages_for_next_call(), {"role": "user", "content": prompt_b}]
    step = 7 if trial.outcome == -7 else 0
    retries_b = 0
    raw_b: str = ""
    heart_score: float | None = None
    anx_score: float | None = None
    calc_seq: list[int] | None = None
    math_correct: int | None = None
    subtract7_count: int | None = None
    for attempt in range(max_parse_retries + 1):
        raw_b = client.chat(msgs_b, params=sampling)
        parsed_b = parse_outcome_reply(raw_b, start_num=trial.calc_start_num, step=step)
        if parsed_b.heart_score is not None and parsed_b.anx_score is not None:
            heart_score = parsed_b.heart_score
            anx_score = parsed_b.anx_score
            calc_seq = parsed_b.calc_seq
            math_correct = parsed_b.math_correct
            subtract7_count = parsed_b.subtract7_count
            break
        retries_b += 1
        log.warning("trial %d: HEART/ANX parse failed (attempt %d); raw=%r", trial.trial_overall, attempt + 1, raw_b[:160])

    history.append_turn("user", prompt_b)
    history.append_turn("assistant", raw_b)

    role_leak = detect_role_leak(raw_a) or detect_role_leak(raw_b)
    invalid_reason = None
    if (
        pred_rating is None
        or pred_confidence is None
        or (predict_heart_speedup and heart_pred_rating is None)
    ):
        invalid_reason = "pred_parse_fail"
    elif heart_score is None or anx_score is None:
        invalid_reason = "scores_parse_fail"

    history.record_trial(
        TrialRecord(
            trial_overall=trial.trial_overall,
            cue=trial.cue,
            outcome=trial.outcome,
            pred_rating=pred_rating,
            heart_score=heart_score,
            anx_score=anx_score,
        )
    )

    return TrialResult(
        trial_overall=trial.trial_overall,
        segment_index=trial.segment_index,
        segment_label=trial.segment_label,
        segment_prob_A_minus7=trial.segment_prob_A_minus7,
        trial_in_segment=trial.trial_in_segment,
        cue=trial.cue,
        outcome=trial.outcome,
        calc_start_num=trial.calc_start_num,
        calc_rule=trial.calc_rule,
        iti_dur=trial.iti_dur,
        pred_rating=_safe_nan(pred_rating),
        pred_confidence=_safe_nan(pred_confidence),
        heart_pred_rating=_safe_nan(heart_pred_rating),
        heart_score=_safe_nan(heart_score),
        anx_score=_safe_nan(anx_score),
        math_correct=math_correct,
        subtract7_count=subtract7_count,
        calc_seq=calc_seq,
        raw_prediction=raw_a,
        raw_outcome_reply=raw_b,
        retries_A=retries_a,
        retries_B=retries_b,
        role_leak=role_leak,
        invalid_reason=invalid_reason,
    )


def _safe_nan(x: float | None) -> float | None:
    if x is None:
        return None
    if isinstance(x, float) and math.isnan(x):
        return None
    return x


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one LLM session (120 trials).")
    parser.add_argument("--base-url", required=True, help="e.g. http://localhost:8001/v1")
    parser.add_argument("--model", required=True, help="vLLM served-model-name, e.g. gemma-3-27b-it")
    parser.add_argument("--persona", required=True, type=Path, help="Path to persona JSON.")
    parser.add_argument(
        "--switch-condition",
        choices=["10-trial", "20-trial", "30-trial", "40-trial"],
        required=True,
    )
    parser.add_argument("--segment-seed", type=int, required=True)
    parser.add_argument("--iti-seed", type=int, default=None)
    parser.add_argument(
        "--history-policy",
        choices=["full", "raw_window", "rolling_summary", "rolling_30_with_summary"],
        default="rolling_summary",
    )
    parser.add_argument(
        "--history-window-trials",
        type=int,
        default=DEFAULT_WINDOW_TRIALS,
        help="Number of recent completed trials retained for windowed history policies.",
    )
    parser.add_argument("--batch-id", default=None, help="Optional batch identifier written to raw/parsed outputs.")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--max-tokens", type=int, default=200)
    parser.add_argument(
        "--prompt-strategy",
        choices=["task_only", "anxiety_reminder"],
        default="task_only",
        help="Prompt strategy for trial B.",
    )
    parser.add_argument(
        "--burden-affect-hint",
        action="store_true",
        help="Tell the LLM that repeatedly subtracting 7 tends to increase tension and heartbeat.",
    )
    parser.add_argument(
        "--predict-heart-speedup",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Ask the LLM to predict heart-speed-up likelihood at cue (Prompt A).",
    )
    parser.add_argument(
        "--total-trials",
        type=int,
        default=None,
        help="Override session length when divisible by segment length (30-trial default: 90).",
    )
    parser.add_argument(
        "--persona-prompt-profile",
        choices=["compact", "compact_enhance", "full"],
        default="compact",
        help="Persona content injected into the system prompt.",
    )
    parser.add_argument("--subject", default=None, help="Override default subject id.")
    parser.add_argument("--out-raw", type=Path, default=None)
    parser.add_argument("--out-parsed", type=Path, default=None)
    parser.add_argument("--no-baseline-probe", action="store_true")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--timeout", type=float, default=90.0)
    parser.add_argument("--max-parse-retries", type=int, default=2)
    parser.add_argument("--log-dir", type=Path, default=LOGS_DIR)
    args = parser.parse_args()

    configure_logging("run_session", log_dir=args.log_dir)
    ensure_dirs()

    persona_pid = args.persona.stem
    default_subject = args.subject or f"LLM_{_short_model(args.model)}_{persona_pid}"
    out_raw = args.out_raw or SESSIONS_RAW_DIR / f"{default_subject}.json"
    out_parsed = args.out_parsed or SESSIONS_PARSED_DIR / f"{default_subject}.csv"

    run_session(
        base_url=args.base_url,
        model=args.model,
        persona_path=args.persona,
        switch_condition=args.switch_condition,
        segment_seed=args.segment_seed,
        iti_seed=args.iti_seed,
        history_policy=args.history_policy,
        history_window_trials=args.history_window_trials,
        batch_id=args.batch_id,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        prompt_strategy=args.prompt_strategy,
        burden_affect_hint=args.burden_affect_hint,
        predict_heart_speedup=args.predict_heart_speedup,
        total_trials=args.total_trials,
        persona_prompt_profile=args.persona_prompt_profile,
        subject=default_subject,
        out_raw=out_raw,
        out_parsed=out_parsed,
        run_baseline_probe=not args.no_baseline_probe,
        api_key=args.api_key,
        timeout=args.timeout,
        max_parse_retries=args.max_parse_retries,
    )


if __name__ == "__main__":
    main()
