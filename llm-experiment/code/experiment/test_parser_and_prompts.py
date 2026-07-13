from __future__ import annotations

import unittest

from code.experiment.parser import parse_outcome_reply, parse_prediction
from code.experiment.prompts import build_system_prompt, trial_prompt_A, trial_prompt_B
from code.experiment.segments import Trial


class PromptAndParserTests(unittest.TestCase):
    def _trial(self, outcome: int) -> Trial:
        return Trial(
            segment_index=1,
            segment_label="100:0",
            segment_prob_A_minus7=1.0,
            trial_overall=1,
            trial_in_segment=1,
            cue="TRIANGLE",
            outcome=outcome,
            calc_start_num=100,
            calc_rule="minus7" if outcome == -7 else "minus0",
            iti_dur=1.0,
        )

    def test_trial_prompt_b_task_only_uses_10_results_format(self) -> None:
        prompt = trial_prompt_B(self._trial(outcome=-7), prompt_strategy="task_only")
        self.assertIn("repeatedly for 10 steps", prompt)
        self.assertIn("10 numbers total", prompt)
        self.assertIn("CALC: r1, r2, r3, r4, r5, r6, r7, r8, r9, r10", prompt)

    def test_trial_prompt_a_requests_prediction_and_confidence(self) -> None:
        prompt = trial_prompt_A(
            self._trial(outcome=-7),
            n_total=120,
            predict_heart_speedup=False,
        )

        self.assertIn("PRED: <number>", prompt)
        self.assertIn("CONF: <number>", prompt)
        self.assertIn("confidence", prompt.lower())
        self.assertNotIn("HEART_PRED", prompt)

    def test_trial_prompt_a_heart_pred_by_default(self) -> None:
        prompt = trial_prompt_A(self._trial(outcome=-7), n_total=120)
        self.assertIn("Question 1c", prompt)
        self.assertIn("HEART_PRED: <number>", prompt)

    def test_parse_prediction_reads_prediction_and_confidence(self) -> None:
        parsed = parse_prediction("PRED: 6.5\nCONF: 8")

        self.assertEqual(parsed.pred_rating, 6.5)
        self.assertEqual(parsed.pred_confidence, 8.0)
        self.assertIsNone(parsed.heart_pred_rating)

    def test_parse_prediction_reads_heart_pred(self) -> None:
        parsed = parse_prediction(
            "PRED: 6.5\nCONF: 8\nHEART_PRED: 7.2",
            require_heart_pred=True,
        )
        self.assertEqual(parsed.heart_pred_rating, 7.2)

    def test_build_system_prompt_heart_pred_instruction_by_default(self) -> None:
        prompt = build_system_prompt(
            dossier="Demo",
            n_trials=120,
            state_anxiety_stai_s=40,
            state_anxiety_band="moderate",
        )
        self.assertIn("heart is to speed up", prompt)

    def test_trial_prompt_b_anxiety_reminder_contains_stai(self) -> None:
        prompt = trial_prompt_B(
            self._trial(outcome=-7),
            prompt_strategy="anxiety_reminder",
            state_anxiety_stai_s=52,
            state_anxiety_band="high",
        )
        self.assertIn("STAI-S 52/80 (high)", prompt)

    def test_build_system_prompt_includes_stai_reference(self) -> None:
        prompt = build_system_prompt(
            dossier="[Identity Card]\nDemo",
            n_trials=120,
            state_anxiety_stai_s=46,
            state_anxiety_band="high",
        )
        self.assertIn("State anxiety reference scale", prompt)
        self.assertIn("STAI-S 46/80 (high)", prompt)

    def test_build_system_prompt_burden_affect_hint(self) -> None:
        prompt = build_system_prompt(
            dossier="Demo",
            n_trials=120,
            state_anxiety_stai_s=40,
            state_anxiety_band="moderate",
            burden_affect_hint=True,
        )
        self.assertIn("high-burden calculation commonly makes people feel tense", prompt)

    def test_build_system_prompt_without_burden_affect_hint(self) -> None:
        prompt = build_system_prompt(
            dossier="Demo",
            n_trials=120,
            state_anxiety_stai_s=40,
            state_anxiety_band="moderate",
            burden_affect_hint=False,
        )
        self.assertNotIn("high-burden calculation commonly makes people feel tense", prompt)

    def test_trial_prompt_b_burden_affect_hint_only_for_minus7(self) -> None:
        minus7 = trial_prompt_B(self._trial(outcome=-7), burden_affect_hint=True)
        zero = trial_prompt_B(self._trial(outcome=0), burden_affect_hint=True)
        self.assertIn("repeatedly subtracting 7 tends to make people feel tense", minus7)
        self.assertNotIn("repeatedly subtracting 7 tends to make people feel tense", zero)

    def test_parse_outcome_reply_new_calc_format(self) -> None:
        raw = "CALC: 93, 86, 79, 72, 65, 58, 51, 44, 37, 30\nHEART: 5\nANX: 4"
        parsed = parse_outcome_reply(raw, start_num=100, step=7)
        self.assertEqual(parsed.math_correct, 1)
        self.assertEqual(parsed.subtract7_count, 10)
        self.assertEqual(parsed.calc_seq[:3], [93, 86, 79])

    def test_parse_outcome_reply_old_calc_format_still_supported(self) -> None:
        raw = "CALC: 100, 93, 86, 79, 72, 65, 58, 51, 44, 37, 30\nHEART: 5\nANX: 4"
        parsed = parse_outcome_reply(raw, start_num=100, step=7)
        self.assertEqual(parsed.math_correct, 1)
        self.assertEqual(parsed.subtract7_count, 10)

    def test_parse_outcome_reply_minus_zero(self) -> None:
        raw = "CALC: 100, 100, 100, 100, 100, 100, 100, 100, 100, 100\nHEART: 2\nANX: 1"
        parsed = parse_outcome_reply(raw, start_num=100, step=0)
        self.assertEqual(parsed.math_correct, 1)
        self.assertIsNone(parsed.subtract7_count)


if __name__ == "__main__":
    unittest.main()
