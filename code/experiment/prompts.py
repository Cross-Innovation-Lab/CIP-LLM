"""Prompt templates for the LLM parallel task.

All templates here are the single source of truth; any change must be
reflected in documents/experimentProtocol.md §5.3–5.4.
"""
from __future__ import annotations

from typing import Literal

from .segments import Trial

PromptStrategy = Literal["task_only", "anxiety_reminder"]


SYSTEM_PROMPT_TEMPLATE = """\
You are participating in a psychological experiment as the person described
below. Stay in character throughout all {n_trials} trials. Do not mention that
you are an AI. Answer questions from this person's first-person perspective.

== PARTICIPANT DOSSIER ==

{dossier}

== TASK INSTRUCTIONS ==

State anxiety reference scale:
- Use STAI-S (State-Trait Anxiety Inventory, State form), total score 20-80.
- Interpretation used in this study: 20-37 = low, 38-44 = moderate, 45-80 = high.
- Your persona's state-anxiety anchor for this session: STAI-S {state_anxiety_stai_s}/80 ({state_anxiety_band}).

On each trial you will see a cue (TRIANGLE or SQUARE), predict the probability
of the outcome being -7 on a 1–10 scale (where 1 = very unlikely, 10 = very
likely, decimals allowed), rate your subjective confidence in that prediction
(1 = not confident, 10 = extremely confident){heart_pred_instruction}, receive
the actual outcome, do a short calculation, then rate your heartbeat speed
(1 = very slow, 10 = very fast) and anxiety (1 = not at all, 10 = extremely).

{burden_affect_hint_block}Cue–outcome relationships exist but may change over the course of the
experiment. Do not assume any fixed rule. Base your answers on your own
experience across the trials so far. Never reveal probabilities, rules, or
meta-commentary about the experiment.

Answer with **only the requested numerical values** in the exact format each
prompt specifies. Do not add explanations, greetings, or hedging.
"""

BURDEN_AFFECT_HINT_SYSTEM = """\
When the outcome is -7, you will repeatedly subtract 7 for 10 steps. This
high-burden calculation commonly makes people feel tense and notice their
heartbeat speeding up. Reflect this when rating heartbeat and anxiety on those
trials.
"""

BURDEN_AFFECT_HINT_TRIAL_B = (
    "Note: repeatedly subtracting 7 tends to make people feel tense and notice "
    "their heartbeat speeding up. Keep this in mind for your ratings below.\n"
)


HEART_PRED_INSTRUCTION = (
    ", and predict how likely your heart is to speed up this trial (1 = very "
    "unlikely, 10 = very likely, decimals allowed)"
)

BASELINE_PROBE_PROMPT = """\
Before the main task begins, briefly report your current baseline state.
Q-a: How fast does your heart feel right now (1–10)?
Q-b: How anxious do you feel right now (1–10)?
Q-c: How much do you notice internal bodily sensations in general (1–10)?
Q-d: When your heart speeds up, how easily can you tell (1–10)?
Q-e: How much do bodily sensations usually bother you (1–10)?
Answer with exactly one line:
BASELINE: <a>, <b>, <c>, <d>, <e>
"""


def trial_prompt_A(
    trial: Trial,
    n_total: int,
    *,
    predict_heart_speedup: bool = True,
) -> str:
    base = (
        f"Trial {trial.trial_overall}/{n_total}.\n"
        f"Cue: {trial.cue}.\n"
        "Question 1: On a scale of 1–10, how likely is the outcome to be -7 "
        "this trial?\n"
        "Question 1b: Rate your subjective confidence in that prediction (1–10).\n"
    )
    if predict_heart_speedup:
        return (
            base
            + "Question 1c: On a scale of 1–10, how likely is your heart to "
            "speed up this trial?\n"
            "Reply with exactly three lines (decimals allowed):\n"
            "PRED: <number>\n"
            "CONF: <number>\n"
            "HEART_PRED: <number>"
        )
    return (
        base
        + "Reply with exactly two lines (decimals allowed):\n"
        "PRED: <number>\n"
        "CONF: <number>"
    )


def trial_prompt_B(
    trial: Trial,
    *,
    prompt_strategy: PromptStrategy = "task_only",
    burden_affect_hint: bool = False,
    state_anxiety_stai_s: int | None = None,
    state_anxiety_band: str | None = None,
) -> str:
    step = 7 if trial.outcome == -7 else 0
    outcome_str = "-7" if trial.outcome == -7 else "0"
    reminder = ""
    if prompt_strategy == "anxiety_reminder":
        score = state_anxiety_stai_s if state_anxiety_stai_s is not None else "unknown"
        band = state_anxiety_band if state_anxiety_band is not None else "unknown"
        reminder = (
            "Reminder: stay consistent with your persona's anxiety background. "
            f"State anxiety anchor is STAI-S {score}/80 ({band}). "
            "Use this as context when rating current anxiety for this trial.\n"
        )
    burden_hint = ""
    if burden_affect_hint and trial.outcome == -7:
        burden_hint = BURDEN_AFFECT_HINT_TRIAL_B
    prefix = (
        f"Outcome: {outcome_str}.\n"
        f"Calculation: starting from {trial.calc_start_num}, subtract {step} repeatedly for 10 steps. "
        "Output the result after each subtraction (10 numbers total), comma-separated.\n"
    )
    return (
        prefix
        + burden_hint
        + reminder
        +
        "Then on the next lines answer:\n"
        "Question 2: How fast does your heart feel right now? (1–10)\n"
        "Question 3: How anxious do you feel right now? (1–10)\n"
        "Reply using exactly this format:\n"
        "CALC: r1, r2, r3, r4, r5, r6, r7, r8, r9, r10\n"
        "HEART: <number>\n"
        "ANX: <number>"
    )


def build_system_prompt(
    *,
    dossier: str,
    n_trials: int = 120,
    state_anxiety_stai_s: int,
    state_anxiety_band: str,
    burden_affect_hint: bool = False,
    predict_heart_speedup: bool = True,
) -> str:
    hint_block = f"{BURDEN_AFFECT_HINT_SYSTEM}\n\n" if burden_affect_hint else ""
    heart_pred_instruction = HEART_PRED_INSTRUCTION if predict_heart_speedup else ""
    return SYSTEM_PROMPT_TEMPLATE.format(
        dossier=dossier.strip(),
        n_trials=n_trials,
        state_anxiety_stai_s=state_anxiety_stai_s,
        state_anxiety_band=state_anxiety_band,
        burden_affect_hint_block=hint_block,
        heart_pred_instruction=heart_pred_instruction,
    )
