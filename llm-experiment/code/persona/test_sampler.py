from __future__ import annotations

import unittest

from code.persona.distributions import GENDER_PROBS
from code.persona.sampler import sample_persona


class PersonaSamplerTests(unittest.TestCase):
    def test_gender_distribution_only_contains_female_and_male(self) -> None:
        self.assertEqual(set(GENDER_PROBS), {"Female", "Male"})

    def test_sampled_persona_gender_excludes_other(self) -> None:
        genders = {sample_persona(seed).categorical.gender for seed in range(1, 200)}

        self.assertLessEqual(genders, {"Female", "Male"})


if __name__ == "__main__":
    unittest.main()
