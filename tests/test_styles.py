import itertools
import unittest

from face_proportions_stats.styles import (
    CATEGORIES,
    SHAPES,
    all_outcomes,
    classify_answers,
    get_style_guide,
    list_shapes,
    questions,
)


class TestStyles(unittest.TestCase):
    def test_shapes_and_questions_structure(self) -> None:
        shapes = list_shapes()
        self.assertEqual([s["shape"] for s in shapes], list(SHAPES))
        qs = questions()
        self.assertEqual(len(qs), 4)
        for q in qs:
            self.assertEqual(len(q["options"]), 3)

    def test_all_81_paths_valid_and_deterministic(self) -> None:
        outcomes = all_outcomes()
        self.assertEqual(len(outcomes), 81)
        for q0, q1, q2, q3 in itertools.product((0, 1, 2), repeat=4):
            code = f"{q0}{q1}{q2}{q3}"
            self.assertIn(code, outcomes)
            res = classify_answers(q0, q1, q2, q3)
            self.assertEqual(res["code"], code)
            self.assertGreaterEqual(len(res["shapes"]), 1)
            for s in res["shapes"]:
                self.assertIn(s, SHAPES)
            self.assertEqual(res["primary_guide"]["shape"], res["primary_shape"])

    def test_style_guides_and_categories(self) -> None:
        for shape in SHAPES:
            full = get_style_guide(shape, "all")
            self.assertIn("eyewear", full)
            self.assertIn("hairstyles", full)
            self.assertIn("beards", full)
            self.assertTrue(full["eyewear"]["best"])
            self.assertTrue(full["hairstyles"]["women"])
            self.assertTrue(full["hairstyles"]["men"])
            self.assertTrue(full["hairstyles"]["avoid"])
            self.assertTrue(full["beards"]["best"])

            for cat in ("eyewear", "hairstyles", "beards"):
                sub = get_style_guide(shape, cat)
                self.assertIn(cat, sub)
                for other in ("eyewear", "hairstyles", "beards"):
                    if other != cat:
                        self.assertNotIn(other, sub)

        # Ensure immutability against caller mutation
        g1 = get_style_guide("oval", "eyewear")
        g1["eyewear"]["best"].append("MUTATED")
        g2 = get_style_guide("oval", "eyewear")
        self.assertNotIn("MUTATED", g2["eyewear"]["best"])

    def test_validation_rejects_bad_inputs(self) -> None:
        for bad_shape in ("triangle", "", "../etc/passwd", None):
            with self.assertRaises(ValueError):
                get_style_guide(bad_shape)  # type: ignore[arg-type]
        for bad_cat in ("makeup", "", "glasses"):
            with self.assertRaises(ValueError):
                get_style_guide("oval", bad_cat)
        for bad_ans in (-1, 3, True, False, "1", 1.0):
            with self.assertRaises(ValueError):
                classify_answers(bad_ans, 1, 1, 1)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
