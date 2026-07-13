"""Sample a full persona dossier from the prior defined in distributions.py.

Public entry: `sample_persona(seed) -> Persona`.
Fully deterministic given the seed.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from .distributions import (
    CORR_SPD,
    EDUCATION_PROBS,
    GENDER_PROBS,
    LIFE_EVENTS,
    MU,
    NUMERIC_DIMS,
    OCCUPATION_BY_EDUCATION,
    SIGMA,
)

SCHEMA_VERSION = "1.1.0"


@dataclass
class PersonaNumeric:
    trait_anxiety: float
    worry_proneness: float
    interoceptive_awareness: float
    body_vigilance: float
    baseline_arousal: float
    state_anxiety_stai_s: int
    bf_openness: float
    bf_conscientiousness: float
    bf_extraversion: float
    bf_agreeableness: float
    bf_neuroticism: float

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass
class PersonaCategorical:
    age: int
    gender: str
    education: str
    occupation: str
    sleep_hours: float
    caffeine_today_mg: float
    menstrual_phase: str  # "NA" if gender != Female
    recent_life_events: list[str]
    mood_word: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Persona:
    pid: str
    seed: int
    schema_version: str
    numeric: PersonaNumeric
    categorical: PersonaCategorical
    narrative_sections: dict[str, str] = field(default_factory=dict)
    rendered_prompt: str = ""

    def to_json(self) -> dict[str, Any]:
        return {
            "pid": self.pid,
            "seed": self.seed,
            "schema_version": self.schema_version,
            "numeric": self.numeric.as_dict(),
            "categorical": self.categorical.as_dict(),
            "narrative_sections": self.narrative_sections,
            "rendered_prompt": self.rendered_prompt,
        }


def _sample_numeric(rng: np.random.Generator) -> PersonaNumeric:
    """Draw from 10-D truncated Gaussian using a Cholesky of CORR_SPD."""
    L = np.linalg.cholesky(CORR_SPD)
    z = L @ rng.standard_normal(len(NUMERIC_DIMS))
    raw = MU + SIGMA * z
    clipped = np.clip(raw, 1.0, 10.0)
    # round to 2 decimals for readability / storage stability
    vals = {name: round(float(v), 2) for name, v in zip(NUMERIC_DIMS, clipped)}
    # Derived state anxiety anchor (STAI-S, 20-80), correlated with trait + baseline state.
    state_anchor_1_10 = np.clip(
        0.6 * vals["baseline_arousal"] + 0.4 * vals["trait_anxiety"] + rng.normal(0.0, 0.6),
        1.0,
        10.0,
    )
    state_anxiety_stai_s = int(round(20 + (float(state_anchor_1_10) - 1.0) * (60.0 / 9.0)))
    vals["state_anxiety_stai_s"] = int(np.clip(state_anxiety_stai_s, 20, 80))
    return PersonaNumeric(**vals)


def _sample_categorical(
    rng: np.random.Generator,
    numeric: PersonaNumeric,
) -> PersonaCategorical:
    # Age
    age = int(np.clip(rng.normal(26, 8), 18, 65))
    # Gender
    gender_names = list(GENDER_PROBS.keys())
    gender_ps = np.array(list(GENDER_PROBS.values()))
    gender = str(rng.choice(gender_names, p=gender_ps))
    # Education — skew toward higher edu with age (light dependence)
    edu_names = list(EDUCATION_PROBS.keys())
    edu_ps = np.array(list(EDUCATION_PROBS.values()))
    if age >= 25:
        edu_ps = edu_ps + np.array([-0.05, -0.02, 0.02, 0.05])
        edu_ps = np.clip(edu_ps, 0.01, None)
        edu_ps = edu_ps / edu_ps.sum()
    education = str(rng.choice(edu_names, p=edu_ps))
    # Occupation conditioned on education
    occupation = str(rng.choice(OCCUPATION_BY_EDUCATION[education]))
    # Sleep hours negatively correlated with trait_anxiety
    sleep_hours = float(
        np.clip(rng.normal(7.0 - 0.1 * (numeric.trait_anxiety - 5.5), 1.2), 3.0, 11.0)
    )
    caffeine_today_mg = float(np.clip(rng.gamma(shape=2.0, scale=60.0), 0.0, 500.0))
    # Menstrual phase only for Female
    if gender == "Female":
        menstrual_phase = str(
            rng.choice(
                ["follicular", "ovulatory", "luteal", "menstrual", "NA"],
                p=[0.25, 0.10, 0.25, 0.15, 0.25],
            )
        )
    else:
        menstrual_phase = "NA"
    # Life events: count biased by trait_anxiety
    n_events_probs = _event_count_probs(numeric.trait_anxiety)
    n_events = int(rng.choice([0, 1, 2], p=n_events_probs))
    if n_events == 0:
        events: list[str] = []
    else:
        events = list(rng.choice(LIFE_EVENTS, size=n_events, replace=False))
    # Mood word based on neuroticism and baseline_arousal
    mood_word = _pick_mood(
        rng=rng,
        neuroticism=numeric.bf_neuroticism,
        arousal=numeric.baseline_arousal,
    )
    return PersonaCategorical(
        age=age,
        gender=gender,
        education=education,
        occupation=occupation,
        sleep_hours=round(sleep_hours, 1),
        caffeine_today_mg=round(caffeine_today_mg, 0),
        menstrual_phase=menstrual_phase,
        recent_life_events=events,
        mood_word=mood_word,
    )


def _event_count_probs(trait_anxiety: float) -> np.ndarray:
    # Higher anxiety → more stressors reported.
    base = np.array([0.55, 0.30, 0.15])
    shift = (trait_anxiety - 5.5) / 10.0  # range roughly [-0.45, +0.45]
    biased = base + np.array([-shift, 0.0, shift])
    biased = np.clip(biased, 0.01, None)
    return biased / biased.sum()


def _pick_mood(*, rng: np.random.Generator, neuroticism: float, arousal: float) -> str:
    if neuroticism >= 7:
        pool = ["uneasy", "tense", "worn out", "on edge"]
    elif neuroticism <= 3.5:
        pool = ["calm", "steady", "relaxed", "content"]
    else:
        pool = ["okay", "neutral", "a bit tired", "focused"]
    if arousal >= 7:
        pool = [w + " and jittery" for w in pool]
    return str(rng.choice(pool))


def sample_persona(seed: int, pid: str | None = None) -> Persona:
    """Deterministic persona sampling given `seed`.

    `pid` defaults to P{seed:08d} for pid uniqueness across batches.
    """
    rng = np.random.default_rng(seed)
    numeric = _sample_numeric(rng)
    categorical = _sample_categorical(rng, numeric)
    pid = pid or f"P{seed:08d}"
    return Persona(
        pid=pid,
        seed=int(seed),
        schema_version=SCHEMA_VERSION,
        numeric=numeric,
        categorical=categorical,
    )
