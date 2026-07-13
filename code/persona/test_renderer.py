from __future__ import annotations

import unittest

from code.persona.renderer import render_prompt_dossier_from_payload


class PersonaRendererTests(unittest.TestCase):
    def _persona_payload(self) -> dict:
        return {
            "pid": "P1",
            "seed": 1,
            "schema_version": "1.1.0",
            "numeric": {
                "trait_anxiety": 7.2,
                "worry_proneness": 6.8,
                "interoceptive_awareness": 4.3,
                "body_vigilance": 8.1,
                "baseline_arousal": 6.6,
                "state_anxiety_stai_s": 52,
                "bf_openness": 5.0,
                "bf_conscientiousness": 4.0,
                "bf_extraversion": 3.0,
                "bf_agreeableness": 6.0,
                "bf_neuroticism": 8.0,
            },
            "categorical": {
                "age": 21,
                "gender": "Male",
                "education": "Graduate",
                "occupation": "data scientist",
                "sleep_hours": 7.2,
                "caffeine_today_mg": 107.0,
                "menstrual_phase": "NA",
                "recent_life_events": [],
                "mood_word": "tense",
            },
            "rendered_prompt": (
                "[Identity Card]\n"
                "Participant code: P1. 21-year-old Male, working as data scientist.\n\n"
                "[Self-introduction]\n"
                "\"Hi, I'm 21 and I work as a data scientist.\""
            ),
        }

    def test_compact_profile_uses_numeric_anchors_without_categorical_narrative(self) -> None:
        dossier = render_prompt_dossier_from_payload(self._persona_payload(), profile="compact")

        self.assertIn("Participant code: P1", dossier)
        self.assertIn("STAI-S 52/80", dossier)
        self.assertIn("Trait anxiety: 7.2/10", dossier)
        self.assertIn("Interoceptive awareness: 4.3/10", dossier)
        self.assertNotIn("21-year-old", dossier)
        self.assertNotIn("data scientist", dossier)
        self.assertNotIn("[Self-introduction]", dossier)

    def test_compact_enhance_profile_adds_age_and_gender_only(self) -> None:
        dossier = render_prompt_dossier_from_payload(
            self._persona_payload(),
            profile="compact_enhance",
        )

        self.assertIn("Participant code: P1", dossier)
        self.assertIn("Age: 21. Gender: Male.", dossier)
        self.assertIn("Trait anxiety: 7.2/10", dossier)
        self.assertNotIn("data scientist", dossier)
        self.assertNotIn("[Self-introduction]", dossier)

    def test_full_profile_uses_stored_rendered_prompt(self) -> None:
        dossier = render_prompt_dossier_from_payload(self._persona_payload(), profile="full")

        self.assertIn("21-year-old Male", dossier)
        self.assertIn("[Self-introduction]", dossier)


if __name__ == "__main__":
    unittest.main()
