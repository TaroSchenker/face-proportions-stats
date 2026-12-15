import math
import unittest

from face_proportions_stats.ratios import (
    bilateral_symmetry_index,
    compute_proportions,
    facial_thirds,
)


class TestRatios(unittest.TestCase):
    def test_canonical_six_shapes(self) -> None:
        cases = [
            ("oval", (19.0, 14.0, 13.0, 11.8), None),
            ("oblong", (22.5, 14.0, 13.5, 12.6), None),
            ("round", (15.0, 14.0, 13.0, 12.0), "rounded"),
            ("square", (15.5, 14.0, 13.8, 13.2), "angular"),
            ("heart", (18.5, 14.0, 14.2, 10.0), None),
            ("diamond", (18.5, 14.5, 11.5, 10.5), None),
        ]
        for expected, dims, corner in cases:
            with self.subTest(expected=expected):
                res = compute_proportions(*dims, jaw_corner=corner)
                self.assertEqual(res["estimated_shape"], expected)
                self.assertIn(expected, res["candidate_shapes"])
                self.assertIn("not a clinical", res["note"].lower())

    def test_compute_proportions_scale_invariance(self) -> None:
        a = compute_proportions(19.0, 14.0, 13.0, 11.8)
        b = compute_proportions(19.0 * 2.5, 14.0 * 2.5, 13.0 * 2.5, 11.8 * 2.5)
        self.assertEqual(a["ratios"], b["ratios"])
        self.assertEqual(a["estimated_shape"], b["estimated_shape"])
        self.assertEqual(a["proportion_code"], b["proportion_code"])

    def test_compute_proportions_rejects_invalid_inputs(self) -> None:
        bad_values = [0, -1, -0.01, float("nan"), float("inf"), float("-inf"), True, False, "14"]
        for bad in bad_values:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    compute_proportions(bad, 14.0, 13.0, 12.0)  # type: ignore[arg-type]
                with self.assertRaises(ValueError):
                    compute_proportions(19.0, bad, 13.0, 12.0)  # type: ignore[arg-type]
                with self.assertRaises(ValueError):
                    compute_proportions(19.0, 14.0, bad, 12.0)  # type: ignore[arg-type]
                with self.assertRaises(ValueError):
                    compute_proportions(19.0, 14.0, 13.0, bad)  # type: ignore[arg-type]

        with self.assertRaises(ValueError):
            compute_proportions(19.0, 14.0, 13.0, 12.0, jaw_corner="sharp")

    def test_facial_thirds_balanced_and_skewed(self) -> None:
        bal = facial_thirds(6.0, 6.0, 6.0)
        self.assertEqual(bal["percentages"], {"upper": 33.33, "middle": 33.33, "lower": 33.33})
        self.assertEqual(bal["max_deviation_pct"], 0.0)
        self.assertEqual(bal["dominant_third"], "balanced")
        self.assertTrue(bal["within_five_pct_balance"])

        skewed = facial_thirds(8.0, 6.0, 6.0)
        self.assertEqual(skewed["percentages"]["upper"], 40.0)
        self.assertEqual(skewed["dominant_third"], "upper")
        self.assertFalse(skewed["within_five_pct_balance"])
        self.assertAlmostEqual(skewed["max_deviation_pct"], 6.67, places=2)

    def test_facial_thirds_validation(self) -> None:
        for bad in (0, -2, math.nan, math.inf, True):
            with self.assertRaises(ValueError):
                facial_thirds(bad, 6.0, 6.0)  # type: ignore[arg-type]

    def test_bilateral_symmetry_index(self) -> None:
        perfect = bilateral_symmetry_index([(4.0, 4.0), (6.5, 6.5)])
        self.assertEqual(perfect["symmetry_index"], 1.0)
        self.assertEqual(perfect["symmetry_percent"], 100.0)
        self.assertEqual(perfect["mean_percent_difference"], 0.0)
        self.assertEqual(perfect["pair_count"], 2)

        # Order invariance: (4, 5) == (5, 4) -> ratio 0.8
        a = bilateral_symmetry_index([(4.0, 5.0), (9.0, 10.0)])
        b = bilateral_symmetry_index([(5.0, 4.0), (10.0, 9.0)])
        self.assertEqual(a["symmetry_index"], b["symmetry_index"])
        self.assertEqual(a["symmetry_index"], 0.85)
        self.assertEqual(a["symmetry_percent"], 85.0)
        self.assertEqual(a["max_pair_asymmetry_ratio"], 0.2)

    def test_bilateral_symmetry_validation(self) -> None:
        for bad in ([], "ab", {"a": 1}, [(1.0,)], [(1.0, 2.0, 3.0)], [(0.0, 1.0)], [(1.0, -2.0)], [(1.0, math.nan)], [(True, 1.0)]):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    bilateral_symmetry_index(bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
