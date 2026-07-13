"""Numeric distributions for persona sampling.

All means, SDs, and correlation coefficients are taken from public norms:
- STAI-T [Spielberger 1983], MAIA-2 [Mehling et al. 2018], PSWQ summary
  in [Julian 2011], Big Five estimates [McCrae & Costa 1987, John et al. 2008].

See documents/personaDesign.md §3 for the full justification.

Hard constraint: these constants must never be adjusted using this
project's own human data (see documents/personaDesign.md §3.3, §8).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Dimension order matters: indices below reference this list.
NUMERIC_DIMS: tuple[str, ...] = (
    "trait_anxiety",
    "worry_proneness",
    "interoceptive_awareness",
    "body_vigilance",
    "baseline_arousal",
    "bf_openness",
    "bf_conscientiousness",
    "bf_extraversion",
    "bf_agreeableness",
    "bf_neuroticism",
)

# Means on the 1–10 scale.
MU = np.array([4.5, 4.8, 5.5, 4.5, 4.0, 5.5, 5.5, 5.5, 5.5, 5.0])

# Standard deviations on the 1–10 scale.
SIGMA = np.array([1.6, 1.8, 1.4, 1.8, 1.5, 1.6, 1.6, 1.6, 1.6, 1.8])

# 10x10 correlation matrix (rows/cols follow NUMERIC_DIMS).
CORR = np.array(
    [
        # anx  worry iaware bodyV arous O     C     E     A     N
        [1.00, 0.60, -0.15, 0.20, 0.55, 0.05, -0.20, -0.30, -0.10, 0.70],
        [0.60, 1.00, -0.10, 0.15, 0.40, 0.10, -0.10, -0.20, -0.05, 0.55],
        [-0.15, -0.10, 1.00, 0.55, 0.00, 0.20, 0.20, 0.05, 0.10, -0.05],
        [0.20, 0.15, 0.55, 1.00, 0.10, 0.10, 0.10, -0.05, 0.05, 0.20],
        [0.55, 0.40, 0.00, 0.10, 1.00, 0.00, -0.10, -0.20, -0.05, 0.50],
        [0.05, 0.10, 0.20, 0.10, 0.00, 1.00, 0.10, 0.20, 0.15, 0.00],
        [-0.20, -0.10, 0.20, 0.10, -0.10, 0.10, 1.00, 0.15, 0.20, -0.30],
        [-0.30, -0.20, 0.05, -0.05, -0.20, 0.20, 0.15, 1.00, 0.25, -0.30],
        [-0.10, -0.05, 0.10, 0.05, -0.05, 0.15, 0.20, 0.25, 1.00, -0.15],
        [0.70, 0.55, -0.05, 0.20, 0.50, 0.00, -0.30, -0.30, -0.15, 1.00],
    ]
)

GENDER_PROBS = {"Female": 0.567, "Male": 0.433}

EDUCATION_PROBS = {
    "HighSchool": 0.15,
    "SomeCollege": 0.20,
    "Bachelor": 0.45,
    "Graduate": 0.20,
}

OCCUPATION_BY_EDUCATION = {
    "HighSchool": ["retail associate", "food service worker", "delivery driver", "unemployed"],
    "SomeCollege": ["student", "administrative assistant", "call center agent", "freelancer"],
    "Bachelor": [
        "junior software engineer",
        "marketing coordinator",
        "nurse",
        "teacher",
        "project coordinator",
        "graduate student",
    ],
    "Graduate": [
        "postdoctoral researcher",
        "physician",
        "data scientist",
        "university lecturer",
        "clinical psychologist",
    ],
}

# Holmes–Rahe-inspired short phrases used for `recent_life_event`.
LIFE_EVENTS = [
    "exam stress",
    "relationship conflict",
    "job transition",
    "moving to a new city",
    "family member illness",
    "financial pressure",
    "heavy deadline at work",
    "parenting stress",
    "loss of a pet",
    "breakup",
    "recent illness recovery",
    "caring for an aging parent",
    "travel fatigue",
]


def _nearest_spd(matrix: np.ndarray) -> np.ndarray:
    """Project a symmetric matrix onto the PSD cone (in case of rounding)."""
    sym = 0.5 * (matrix + matrix.T)
    w, v = np.linalg.eigh(sym)
    w = np.clip(w, 1e-6, None)
    return v @ np.diag(w) @ v.T


CORR_SPD = _nearest_spd(CORR)
