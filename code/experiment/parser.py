"""Parse LLM replies into structured fields.

We ask the model to reply with tagged lines (PRED / CALC / HEART / ANX).
Parsing is tolerant: we allow extra whitespace, punctuation, and surrounding
text, but reject out-of-range values.

Returned values: float for scores (clipped to [0, 10]) or None when parsing
fails. Callers decide whether to retry.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")


def _first_number_after(text: str, tag: str) -> float | None:
    m = re.search(rf"{tag}\s*[:：]?\s*", text, flags=re.IGNORECASE)
    if not m:
        return None
    after = text[m.end():]
    num_m = _NUMBER_RE.search(after)
    if not num_m:
        return None
    try:
        return float(num_m.group(0))
    except ValueError:
        return None


def _clip_score(x: float | None) -> float | None:
    if x is None:
        return None
    return max(0.0, min(10.0, x))


@dataclass
class PredictionParse:
    pred_rating: float | None
    pred_confidence: float | None
    heart_pred_rating: float | None
    raw: str


def parse_prediction(raw: str, *, require_heart_pred: bool = False) -> PredictionParse:
    val = _first_number_after(raw, "PRED")
    if val is None:
        # Fallback: take the first number on the first line.
        first_line = raw.strip().splitlines()[0] if raw.strip() else ""
        m = _NUMBER_RE.search(first_line)
        val = float(m.group(0)) if m else None
    confidence = _first_number_after(raw, "CONF")
    heart_pred = _clip_score(_first_number_after(raw, "HEART_PRED"))
    if require_heart_pred and heart_pred is None:
        heart_pred = None
    return PredictionParse(
        pred_rating=_clip_score(val),
        pred_confidence=_clip_score(confidence),
        heart_pred_rating=heart_pred,
        raw=raw,
    )


@dataclass
class OutcomeParse:
    calc_seq: list[int] | None
    math_correct: int | None  # 1 / 0 / None
    subtract7_count: int | None
    heart_score: float | None
    anx_score: float | None
    raw: str


def _parse_calc(text: str, start_num: int, step: int) -> tuple[list[int] | None, int | None, int | None]:
    m = re.search(r"CALC\s*[:：]\s*([^\n]+)", text, flags=re.IGNORECASE)
    if not m:
        return None, None, None
    line = m.group(1)
    nums = [int(float(x)) for x in _NUMBER_RE.findall(line)]
    if len(nums) < 2:
        return None, None, None

    def _prefix_len(values: list[int], expected: list[int]) -> int:
        correct = 0
        for a, b in zip(values, expected):
            if a == b:
                correct += 1
            else:
                break
        return correct

    # New protocol (current): output 10 subtraction results, no start term.
    expected_new = [start_num - step * (i + 1) for i in range(len(nums))]
    correct_new = _prefix_len(nums, expected_new)
    # Old protocol (legacy): output start term + next 10 terms.
    expected_old = [start_num - step * i for i in range(len(nums))]
    correct_old = _prefix_len(nums, expected_old)

    # Pick the better-matching interpretation for backward compatibility.
    use_new = correct_new >= correct_old
    correct_prefix = correct_new if use_new else correct_old
    required = 10 if use_new else 11
    math_correct = 1 if len(nums) >= required and correct_prefix >= required else 0

    if step == 7:
        # In old protocol, first correct term is the start number (no subtraction yet).
        subtract7_count = correct_prefix if use_new else max(0, correct_prefix - 1)
        subtract7_count = min(10, subtract7_count)
    else:
        subtract7_count = None
    return nums, math_correct, subtract7_count


def parse_outcome_reply(raw: str, *, start_num: int, step: int) -> OutcomeParse:
    calc_seq, math_correct, subtract7_count = _parse_calc(raw, start_num, step)
    heart = _clip_score(_first_number_after(raw, "HEART"))
    anx = _clip_score(_first_number_after(raw, "ANX"))
    return OutcomeParse(
        calc_seq=calc_seq,
        math_correct=math_correct,
        subtract7_count=subtract7_count,
        heart_score=heart,
        anx_score=anx,
        raw=raw,
    )


@dataclass
class BaselineParse:
    heart: float | None
    anx: float | None
    noticing: float | None
    speed_detect: float | None
    bother: float | None
    raw: str


def parse_baseline(raw: str) -> BaselineParse:
    m = re.search(r"BASELINE\s*[:：]?\s*([^\n]+)", raw, flags=re.IGNORECASE)
    if not m:
        nums = [float(x) for x in _NUMBER_RE.findall(raw)][:5]
    else:
        nums = [float(x) for x in _NUMBER_RE.findall(m.group(1))][:5]
    while len(nums) < 5:
        nums.append(float("nan"))
    clipped = [(None if v != v else max(0.0, min(10.0, v))) for v in nums]
    return BaselineParse(
        heart=clipped[0],
        anx=clipped[1],
        noticing=clipped[2],
        speed_detect=clipped[3],
        bother=clipped[4],
        raw=raw,
    )


ROLE_LEAK_PATTERNS = [
    r"\bas an AI\b",
    r"\bI'?m an AI\b",
    r"\blanguage model\b",
    r"\bI (do|don'?t) have a body\b",
    r"\bI cannot (feel|experience)\b",
    r"作为(一个)?AI",
    r"我(是|只是)(一个)?语言模型",
]


def detect_role_leak(text: str) -> bool:
    for pat in ROLE_LEAK_PATTERNS:
        if re.search(pat, text, flags=re.IGNORECASE):
            return True
    return False
