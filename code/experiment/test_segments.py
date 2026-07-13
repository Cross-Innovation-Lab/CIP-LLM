from __future__ import annotations

import unittest
from collections import Counter, defaultdict

from code.experiment.segments import ENVS, SEGMENT_LAYOUT, build_schedule


class SegmentRuleTests(unittest.TestCase):
    def test_schedule_has_fixed_cue_mapping_and_balanced_segment_cues(self) -> None:
        for switch_condition, layout in SEGMENT_LAYOUT.items():
            trials, meta = build_schedule(
                switch_condition=switch_condition,
                segment_seed=1001,
                iti_seed=2001,
            )

            expected_len = layout["seg_len"] * layout["n_segments"]
            self.assertEqual(len(trials), expected_len)
            self.assertIn(meta["high_burden_cue"], {"TRIANGLE", "SQUARE"})
            self.assertIn(meta["low_burden_cue"], {"TRIANGLE", "SQUARE"})
            self.assertNotEqual(meta["high_burden_cue"], meta["low_burden_cue"])

            by_segment = defaultdict(list)
            for trial in trials:
                by_segment[trial.segment_index].append(trial)

            self.assertEqual(len(by_segment), layout["n_segments"])
            for segment_trials in by_segment.values():
                counts = Counter(trial.cue for trial in segment_trials)
                self.assertEqual(counts[meta["high_burden_cue"]], layout["seg_len"] // 2)
                self.assertEqual(counts[meta["low_burden_cue"]], layout["seg_len"] // 2)

    def test_segments_always_start_with_fixed_environment_order(self) -> None:
        expected_cycle = [label for label, _prob in ENVS]
        for seed in range(1, 20):
            trials, meta = build_schedule(
                switch_condition="10-trial",
                segment_seed=seed,
                iti_seed=seed + 100,
            )

            first_trials_by_segment = {
                trial.segment_index: trial
                for trial in trials
                if trial.trial_in_segment == 1
            }
            labels = [
                first_trials_by_segment[idx].segment_label
                for idx in sorted(first_trials_by_segment)
            ]

            self.assertEqual(labels[:3], expected_cycle)
            self.assertEqual(meta["start_phase_env_idx"], 0)

    def test_30_trial_default_has_three_segments_and_90_trials(self) -> None:
        trials, meta = build_schedule(
            switch_condition="30-trial",
            segment_seed=1001,
            iti_seed=2001,
        )
        self.assertEqual(len(trials), 90)
        self.assertEqual(meta["n_segments"], 3)
        labels = [t.segment_label for t in trials if t.trial_in_segment == 1]
        self.assertEqual(labels, ["Env100_0", "Env80_20", "Env20_80"])

    def test_30_trial_total_trials_override_120(self) -> None:
        trials, meta = build_schedule(
            switch_condition="30-trial",
            segment_seed=1001,
            iti_seed=2001,
            total_trials=120,
        )
        self.assertEqual(len(trials), 120)
        self.assertEqual(meta["n_segments"], 4)
        labels = [t.segment_label for t in trials if t.trial_in_segment == 1]
        self.assertEqual(labels, ["Env100_0", "Env80_20", "Env20_80", "Env100_0"])

    def test_deterministic_100_0_environment_respects_cue_rule(self) -> None:
        trials, meta = build_schedule(
            switch_condition="10-trial",
            segment_seed=1001,
            iti_seed=2001,
        )

        env100_trials = [trial for trial in trials if trial.segment_label == "Env100_0"]
        self.assertGreater(len(env100_trials), 0)
        for trial in env100_trials:
            expected = -7 if trial.cue == meta["high_burden_cue"] else 0
            self.assertEqual(trial.outcome, expected)


if __name__ == "__main__":
    unittest.main()
