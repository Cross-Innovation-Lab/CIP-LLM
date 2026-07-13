from __future__ import annotations

import unittest

from code.analysis.parse_raw import session_to_rows


class ParseRawTests(unittest.TestCase):
    def test_session_to_rows_includes_batch_and_history_window(self) -> None:
        payload = {
            "meta": {
                "subject": "LLM_test",
                "base_model": "gemma-3-27b-it",
                "assigned_switch_condition": "10-trial",
                "persona_pid": "P1",
                "persona_seed": 1,
                "persona_schema_version": "1.1.0",
                "history_policy": "raw_window",
                "history_window_trials": 20,
                "batch_id": "batch_a",
                "prompt_strategy": "task_only",
                "burden_affect_hint": True,
                "predict_heart_speedup": True,
                "state_anxiety_stai_s": 34,
                "state_anxiety_band": "low",
                "persona_prompt_profile": "compact",
                "sampling": {"temperature": 0.7, "top_p": 0.9},
                "segment_seed": 1001,
                "iti_seed": 1001,
                "started_at": "2026-05-11T00:00:00Z",
            },
            "persona": {
                "numeric": {
                    "trait_anxiety": 4.0,
                    "interoceptive_awareness": 5.0,
                },
                "categorical": {
                    "age": 21,
                    "gender": "Female",
                },
            },
            "trials": [
                {
                    "segment_index": 1,
                    "segment_label": "Env100_0",
                    "segment_prob_A_minus7": 1.0,
                    "trial_overall": 1,
                    "trial_in_segment": 1,
                    "cue": "SQUARE",
                    "outcome": -7,
                    "pred_rating": 6.0,
                    "pred_confidence": 8.0,
                    "heart_pred_rating": 6.5,
                    "calc_start_num": 123,
                    "calc_rule": "subtract_7",
                    "math_correct": 1,
                    "subtract7_count": 10,
                    "heart_score": 5.0,
                    "anx_score": 4.0,
                    "iti_dur": 1.5,
                    "invalid_reason": None,
                    "role_leak": False,
                    "retries_A": 0,
                    "retries_B": 0,
                }
            ],
        }

        row = session_to_rows(payload)[0]

        self.assertEqual(row["batch_id"], "batch_a")
        self.assertEqual(row["history_window_trials"], 20)
        self.assertEqual(row["persona_prompt_profile"], "compact")
        self.assertEqual(row["pred_confidence"], 8.0)
        self.assertEqual(row["temperature"], 0.7)
        self.assertEqual(row["top_p"], 0.9)
        self.assertTrue(row["burden_affect_hint"])
        self.assertTrue(row["predict_heart_speedup"])
        self.assertEqual(row["heart_pred_rating"], 6.5)


if __name__ == "__main__":
    unittest.main()
