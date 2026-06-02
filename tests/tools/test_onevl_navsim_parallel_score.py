import unittest

from starVLA.tools.onevl_navsim_parallel_score import _extract_primary_score_from_rows


class OneVLNavsimParallelScoreTest(unittest.TestCase):
    def test_extracts_two_stage_combined_score_first(self) -> None:
        score, source = _extract_primary_score_from_rows(
            [
                {"token": "average", "valid": False, "score": 0.9},
                {"token": "extended_pdm_score_combined", "valid": True, "score": 0.21},
            ]
        )

        self.assertAlmostEqual(score, 0.21)
        self.assertEqual(source, "extended_pdm_score_combined")

    def test_extracts_single_stage_average_score(self) -> None:
        score, source = _extract_primary_score_from_rows(
            [
                {"token": "token_a", "valid": True, "score": 0.5},
                {"token": "token_b", "valid": True, "score": 1.0},
                {"token": "average", "valid": False, "score": 0.75},
            ]
        )

        self.assertAlmostEqual(score, 0.75)
        self.assertEqual(source, "average")

    def test_falls_back_to_valid_scenario_mean(self) -> None:
        score, source = _extract_primary_score_from_rows(
            [
                {"token": "token_a", "valid": True, "score": 0.25},
                {"token": "token_b", "valid": "true", "score": 0.75},
                {"token": "token_c", "valid": False, "score": 1.0},
            ]
        )

        self.assertAlmostEqual(score, 0.5)
        self.assertEqual(source, "valid_scenario_score_mean")


if __name__ == "__main__":
    unittest.main()
