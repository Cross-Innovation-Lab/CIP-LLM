from __future__ import annotations

import unittest

from code.experiment.history import ConversationHistory, TrialRecord


def _assert_roles_alternate(msgs: list[dict]) -> None:
    # Skip system; enforce alternation among chat turns.
    turns = [m["role"] for m in msgs if m["role"] != "system"]
    if turns and turns[0] != "user":
        raise AssertionError(f"first non-system role must be user, got {turns[0]}")
    for i in range(1, len(turns)):
        if turns[i] == turns[i - 1]:
            raise AssertionError(f"non-alternating roles: ... {turns[i-1]}, {turns[i]} ...")


class HistoryTests(unittest.TestCase):
    def _history_with_trials(
        self,
        *,
        policy: str,
        n_trials: int,
        window_trials: int = 30,
    ) -> ConversationHistory:
        h = ConversationHistory(policy=policy, system_prompt="sys", window_trials=window_trials)
        for t in range(1, n_trials + 1):
            h.append_turn("user", f"trial{t}-A")
            h.append_turn("assistant", f"trial{t}-A-reply")
            h.append_turn("user", f"trial{t}-B")
            h.append_turn("assistant", f"trial{t}-B-reply")
            h.record_trial(
                TrialRecord(
                    trial_overall=t,
                    cue="TRIANGLE",
                    outcome=0,
                    pred_rating=5.0,
                    heart_score=5.0,
                    anx_score=5.0,
                )
            )
        return h

    def test_rolling_history_preserves_role_alternation(self) -> None:
        h = self._history_with_trials(policy="rolling_30_with_summary", n_trials=31)

        msgs = h.messages_for_next_call()
        self.assertEqual(msgs[0]["role"], "system")
        self.assertEqual(msgs[1]["role"], "user")
        _assert_roles_alternate(msgs)

    def test_raw_window_keeps_recent_trials_without_summary(self) -> None:
        h = self._history_with_trials(policy="raw_window", n_trials=5, window_trials=2)

        msgs = h.messages_for_next_call()

        self.assertEqual(msgs[0], {"role": "system", "content": "sys"})
        self.assertEqual(len(msgs), 1 + 2 * 4)
        contents = [m["content"] for m in msgs]
        self.assertNotIn("[Summary of past trials]", "\n".join(contents))
        self.assertNotIn("trial3-A", contents)
        self.assertIn("trial4-A", contents)
        self.assertIn("trial5-B-reply", contents)
        _assert_roles_alternate(msgs)

    def test_rolling_summary_keeps_recent_trials_with_summary(self) -> None:
        h = self._history_with_trials(policy="rolling_summary", n_trials=5, window_trials=2)

        msgs = h.messages_for_next_call()

        self.assertEqual(len(msgs), 1 + 2 * 4)
        self.assertIn("[Summary of past trials] Trials 1\u20133", msgs[1]["content"])
        self.assertIn("[Continue from the retained trial history below.]", msgs[1]["content"])
        self.assertIn("trial4-A", msgs[1]["content"])
        self.assertNotIn("trial3-A-reply", [m["content"] for m in msgs])
        _assert_roles_alternate(msgs)

    def test_full_history_keeps_all_turns(self) -> None:
        h = self._history_with_trials(policy="full", n_trials=5, window_trials=2)

        msgs = h.messages_for_next_call()

        self.assertEqual(len(msgs), 1 + 5 * 4)
        self.assertIn("trial1-A", [m["content"] for m in msgs])
        self.assertIn("trial5-B-reply", [m["content"] for m in msgs])
        _assert_roles_alternate(msgs)

    def test_window_keeps_in_flight_turn_in_addition_to_completed_trials(self) -> None:
        h = self._history_with_trials(policy="raw_window", n_trials=3, window_trials=2)
        h.append_turn("user", "trial4-A")
        h.append_turn("assistant", "trial4-A-reply")

        msgs = h.messages_for_next_call()
        contents = [m["content"] for m in msgs]

        self.assertEqual(len(msgs), 1 + 2 * 4 + 2)
        self.assertNotIn("trial1-A", contents)
        self.assertIn("trial2-A", contents)
        self.assertIn("trial4-A-reply", contents)
        _assert_roles_alternate(msgs)


if __name__ == "__main__":
    unittest.main()
