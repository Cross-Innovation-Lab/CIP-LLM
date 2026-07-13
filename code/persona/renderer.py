"""Render a Persona dataclass into an 8-section textual dossier.

Sections follow documents/personaDesign.md §2:
  1. Identity Card
  2. Demographics
  3. Psychosocial Backdrop
  4. Personality (Big Five)
  5. Coping & Worry Style
  6. Interoceptive Narrative
  7. Current-Day State
  8. Self-introduction

The rendered string (plus task instructions) is what goes into the LLM system prompt.
"""
from __future__ import annotations

from typing import Any, Callable, Literal, Mapping

import numpy as np

from .sampler import Persona

PersonaPromptProfile = Literal["compact", "compact_enhance", "full"]


def _band(v: float) -> str:
    if v < 3.5:
        return "low"
    if v < 7.0:
        return "moderate"
    return "high"


def _stai_band(score: int) -> str:
    # Study-specific interpretation bands for STAI-S total score.
    if score <= 37:
        return "low"
    if score <= 44:
        return "moderate"
    return "high"


def _rng_from_seed(seed: int, salt: str) -> np.random.Generator:
    # Narrative template choice must be deterministic, but independent of numeric RNG.
    h = (seed * 1_000_003) ^ (hash(salt) & 0xFFFFFFFF)
    return np.random.default_rng(h & 0xFFFFFFFF)


def _pick(rng: np.random.Generator, pool: list[str]) -> str:
    return str(rng.choice(pool))


def _identity_card(p: Persona) -> str:
    n = p.numeric
    c = p.categorical
    return (
        "[Identity Card]\n"
        f"Participant code: {p.pid}. {c.age}-year-old {c.gender}, working as {c.occupation}.\n"
        f"State anxiety anchor (STAI-S): {n.state_anxiety_stai_s}/80 "
        f"({_stai_band(n.state_anxiety_stai_s)}; bands: 20-37 low, 38-44 moderate, 45-80 high).\n"
        f"Key anchors: trait anxiety {n.trait_anxiety:.1f}/10 ({_band(n.trait_anxiety)}); "
        f"interoceptive awareness {n.interoceptive_awareness:.1f}/10 ({_band(n.interoceptive_awareness)})."
    )


def _demographics(p: Persona) -> str:
    c = p.categorical
    return (
        "[Demographics]\n"
        f"- Age: {c.age}\n"
        f"- Gender: {c.gender}\n"
        f"- Education: {c.education}\n"
        f"- Occupation: {c.occupation}"
    )


def _psychosocial(p: Persona) -> str:
    rng = _rng_from_seed(p.seed, "psychosocial")
    if not p.categorical.recent_life_events:
        stress_line = "No significant recent life stressors; daily routine has been stable."
    else:
        events = ", ".join(p.categorical.recent_life_events)
        stress_line = f"Recent stressors: {events}."
    # Social support depends (loosely) on extraversion / neuroticism
    if p.numeric.bf_extraversion >= 6.5 and p.numeric.bf_neuroticism < 6.5:
        support = "Has a close circle of friends and talks with them often."
    elif p.numeric.bf_extraversion < 4:
        support = "Prefers solitude; limited day-to-day social contact."
    else:
        support = _pick(
            rng,
            [
                "Maintains a small group of trusted friends.",
                "Contacts family weekly for support.",
                "Has one or two close confidants.",
            ],
        )
    return f"[Psychosocial Backdrop]\n{stress_line} {support}"


def _personality(p: Persona) -> str:
    n = p.numeric
    return (
        "[Personality (Big Five)]\n"
        f"- Openness: {n.bf_openness:.1f}/10 ({_band(n.bf_openness)})\n"
        f"- Conscientiousness: {n.bf_conscientiousness:.1f}/10 ({_band(n.bf_conscientiousness)})\n"
        f"- Extraversion: {n.bf_extraversion:.1f}/10 ({_band(n.bf_extraversion)})\n"
        f"- Agreeableness: {n.bf_agreeableness:.1f}/10 ({_band(n.bf_agreeableness)})\n"
        f"- Neuroticism: {n.bf_neuroticism:.1f}/10 ({_band(n.bf_neuroticism)})"
    )


def _coping(p: Persona) -> str:
    rng = _rng_from_seed(p.seed, "coping")
    lines: list[str] = []
    # Worry tendency
    w = p.numeric.worry_proneness
    if w >= 7:
        lines.append(
            _pick(
                rng,
                [
                    "Tends to worry about many things throughout the day.",
                    "Finds it hard to stop anxious thoughts once they start.",
                    "Replays conversations and decisions often.",
                ],
            )
        )
    elif w <= 3.5:
        lines.append(
            _pick(
                rng,
                [
                    "Rarely worries; prefers to handle things as they come.",
                    "Does not dwell on uncertain outcomes.",
                ],
            )
        )
    else:
        lines.append("Worries occasionally, usually about concrete tasks or deadlines.")
    # Approach/avoidance in stress
    if p.numeric.bf_neuroticism >= 6.5:
        lines.append(
            _pick(
                rng,
                [
                    "Under stress, tends to overthink or avoid the source.",
                    "Stress often leads to rumination before action.",
                ],
            )
        )
    else:
        lines.append(
            _pick(
                rng,
                [
                    "Under stress, tries to act rather than ruminate.",
                    "Handles pressure by making a plan and following it.",
                ],
            )
        )
    # Body vigilance
    bv = p.numeric.body_vigilance
    if bv >= 7:
        lines.append("Is often alert to uncomfortable body sensations.")
    elif bv <= 3.5:
        lines.append("Does not track body sensations closely.")
    return "[Coping & Worry Style]\n" + " ".join(lines)


def _interoceptive_narrative(p: Persona) -> str:
    ia = p.numeric.interoceptive_awareness
    bv = p.numeric.body_vigilance
    rng = _rng_from_seed(p.seed, "intero")
    high_ia_high_bv = [
        "I'm often aware of my heartbeat, especially in quiet moments. When my chest flutters, I notice immediately.",
        "I can feel my pulse in my neck when things get tense, and it sometimes makes me anxious.",
        "Small body sensations catch my attention quickly and I tend to keep an eye on them.",
        "I notice when my breathing changes, and if my heart speeds up I feel it right away.",
    ]
    high_ia_low_bv = [
        "I can usually tell when my body signals are changing, but I don't dwell on them.",
        "I'm tuned in to my body, but I take sensations in stride.",
        "I notice shifts in how I feel physically and find that information useful without worrying.",
        "I feel my heartbeat and breath without getting preoccupied by either.",
    ]
    low_ia_high_bv = [
        "Body sensations bother me even when I can't quite pinpoint what they are.",
        "Sometimes my chest feels uncomfortable and I get anxious without knowing exactly why.",
        "I worry about physical symptoms more than I understand them.",
        "When something feels off, I get tense even if it's vague.",
    ]
    low_ia_low_bv = [
        "I rarely pay attention to what my body is doing unless something hurts.",
        "My body mostly runs in the background; I'm not very tuned in.",
        "I don't usually notice my heartbeat or breathing unless I really try to.",
        "I'm not particularly aware of internal sensations.",
    ]
    if ia >= 5.5 and bv >= 5.5:
        pool = high_ia_high_bv
    elif ia >= 5.5:
        pool = high_ia_low_bv
    elif bv >= 5.5:
        pool = low_ia_high_bv
    else:
        pool = low_ia_low_bv
    return "[Interoceptive Narrative]\n" + _pick(rng, pool)


def _current_day_state(p: Persona) -> str:
    c = p.categorical
    parts = [
        f"Slept {c.sleep_hours:.1f} hours last night.",
        f"Has had about {int(c.caffeine_today_mg)} mg of caffeine today.",
    ]
    if c.menstrual_phase != "NA":
        parts.append(f"Menstrual phase: {c.menstrual_phase}.")
    parts.append(f"Current mood: {c.mood_word}.")
    return "[Current-Day State]\n" + " ".join(parts)


def _self_introduction(p: Persona) -> str:
    rng = _rng_from_seed(p.seed, "selfintro")
    c = p.categorical
    life_phrase = (
        f"I've been dealing with {', '.join(c.recent_life_events)}."
        if c.recent_life_events
        else "Life's been relatively steady lately."
    )
    sleep_phrase = (
        "didn't sleep great" if c.sleep_hours < 6 else ("slept okay" if c.sleep_hours < 7.5 else "slept well")
    )
    caff_phrase = (
        "no coffee yet" if c.caffeine_today_mg < 40 else ("one cup of coffee" if c.caffeine_today_mg < 150 else "a couple of coffees")
    )
    templates = [
        'Hi, I\'m {age} and I work as a {occupation}. {life_phrase} Lately I\'ve been feeling {mood}. '
        'I {sleep_phrase} last night and had {caff}.',
        'I\'m a {age}-year-old {occupation}. {life_phrase} Today I feel {mood}, '
        '{sleep_phrase} last night, and {caff} so far.',
    ]
    tmpl = _pick(rng, templates)
    text = tmpl.format(
        age=c.age,
        occupation=c.occupation,
        life_phrase=life_phrase,
        mood=c.mood_word,
        sleep_phrase=sleep_phrase,
        caff=caff_phrase,
    )
    return f'[Self-introduction]\n"{text}"'


SECTION_FNS: list[Callable[[Persona], str]] = [
    _identity_card,
    _demographics,
    _psychosocial,
    _personality,
    _coping,
    _interoceptive_narrative,
    _current_day_state,
    _self_introduction,
]


def render_dossier(p: Persona) -> tuple[dict[str, str], str]:
    """Return (section_map, full_text)."""
    sections: dict[str, str] = {}
    for fn in SECTION_FNS:
        text = fn(p)
        # First line is the bracketed section header, rest is body.
        header, _, body = text.partition("\n")
        key = header.strip("[]").lower().replace(" ", "_").replace("(", "").replace(")", "")
        sections[key] = body.strip()
    full = "\n\n".join(fn(p) for fn in SECTION_FNS)
    return sections, full


def render_prompt_dossier_from_payload(
    persona: Mapping[str, Any],
    *,
    profile: PersonaPromptProfile = "compact",
) -> str:
    """Render the persona block that is injected into the experiment prompt.

    `compact` is the default experimental profile: it uses only numeric anchors
    and avoids demographic or generated narrative fields. `compact_enhance`
    adds age and gender on top of the compact anchors. `full` preserves the
    original 8-section dossier for explicit ablation runs.
    """
    if profile == "full":
        rendered = str(persona.get("rendered_prompt", "")).strip()
        if not rendered:
            raise ValueError("full persona prompt profile requires `rendered_prompt`")
        return rendered
    if profile == "compact":
        return _render_compact_prompt_dossier(persona)
    if profile == "compact_enhance":
        return _render_compact_prompt_dossier(persona, include_demographics=True)
    raise ValueError(f"unknown persona prompt profile: {profile}")


def _demographics_line(persona: Mapping[str, Any]) -> str:
    categorical = persona.get("categorical", {}) or {}
    if not isinstance(categorical, Mapping):
        return ""
    age = categorical.get("age")
    gender = categorical.get("gender")
    if age is None or not gender:
        return ""
    return f"Age: {int(age)}. Gender: {gender}.\n"


def _render_compact_prompt_dossier(
    persona: Mapping[str, Any],
    *,
    include_demographics: bool = False,
) -> str:
    numeric = persona.get("numeric", {}) or {}
    if not isinstance(numeric, Mapping):
        raise ValueError("persona numeric field must be an object")
    pid = str(persona.get("pid", "UNKNOWN"))
    state_anxiety_stai_s = int(_num(numeric, "state_anxiety_stai_s", 50))

    trait_anxiety = _num(numeric, "trait_anxiety", 5.5)
    interoceptive_awareness = _num(numeric, "interoceptive_awareness", 5.5)
    worry_proneness = _num(numeric, "worry_proneness", trait_anxiety)
    body_vigilance = _num(numeric, "body_vigilance", interoceptive_awareness)
    baseline_arousal = _num(numeric, "baseline_arousal", 5.5)
    bf_neuroticism = _num(numeric, "bf_neuroticism", trait_anxiety)
    bf_extraversion = _num(numeric, "bf_extraversion", 5.5)
    bf_conscientiousness = _num(numeric, "bf_conscientiousness", 5.5)

    demographics = _demographics_line(persona) if include_demographics else ""

    return (
        "[Participant Anchors]\n"
        f"Participant code: {pid}.\n"
        f"{demographics}"
        f"State anxiety anchor: STAI-S {state_anxiety_stai_s}/80 "
        f"({_stai_band(state_anxiety_stai_s)}; bands: 20-37 low, 38-44 moderate, 45-80 high).\n"
        f"Trait anxiety: {trait_anxiety:.1f}/10 ({_band(trait_anxiety)}).\n"
        f"Interoceptive awareness: {interoceptive_awareness:.1f}/10 ({_band(interoceptive_awareness)}).\n"
        f"Worry proneness: {worry_proneness:.1f}/10 ({_band(worry_proneness)}).\n"
        f"Body vigilance: {body_vigilance:.1f}/10 ({_band(body_vigilance)}).\n"
        f"Baseline arousal: {baseline_arousal:.1f}/10 ({_band(baseline_arousal)}).\n\n"
        "[Personality Anchors]\n"
        f"Neuroticism: {bf_neuroticism:.1f}/10 ({_band(bf_neuroticism)}).\n"
        f"Extraversion: {bf_extraversion:.1f}/10 ({_band(bf_extraversion)}).\n"
        f"Conscientiousness: {bf_conscientiousness:.1f}/10 ({_band(bf_conscientiousness)}).\n\n"
        "[Response Guidance]\n"
        "Use these stable anchors to answer as one internally consistent participant. "
        "Let prediction ratings depend on the cue-outcome history you have observed. "
        "Let heartbeat and anxiety ratings vary with outcome, calculation burden, "
        "baseline arousal, worry proneness, body vigilance, and state anxiety."
    )


def _num(source: Mapping[str, Any], key: str, default: float) -> float:
    raw = source.get(key, default)
    if isinstance(raw, (int, float)):
        return float(raw)
    return float(default)
