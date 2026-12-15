import math
import unittest

from face_proportions_stats.dataset import (
    DATASET_DOI,
    DATASET_LICENSE,
    DATASET_SOURCE_URL,
    dataset_metadata,
    dataset_summary,
    get_shape_stat,
    load_face_shape_stats,
    load_symmetry_bands,
    lookup_symmetry_band,
)


class TestDataset(unittest.TestCase):
    def test_face_shape_csv_integrity(self) -> None:
        rows = load_face_shape_stats()
        self.assertEqual(len(rows), 6)
        self.assertEqual(sum(r.analyses for r in rows), 2_048_842)
        for r in rows:
            self.assertEqual(r.denominator_analyses, 2_048_842)
            self.assertEqual(
                r.analyses_august + r.analyses_september + r.analyses_october,
                r.analyses,
            )
            self.assertEqual(r.period_start_utc, "2026-08-01")
            self.assertEqual(r.period_end_utc, "2026-10-31")

        oval = get_shape_stat("Oval")
        self.assertEqual(oval.analyses, 1_003_805)
        self.assertEqual(oval.share_percent, 49.0)

    def test_symmetry_bands_csv_integrity(self) -> None:
        bands = load_symmetry_bands()
        self.assertEqual(len(bands), 7)
        self.assertEqual(sum(b.analyses for b in bands), 2_015_960)
        self.assertEqual(bands[-1].cumulative_analyses, 2_015_960)
        self.assertEqual(bands[-1].cumulative_share_percent, 100.0)

    def test_metadata_and_summary(self) -> None:
        meta = dataset_metadata()
        self.assertEqual(meta["doi"], DATASET_DOI)
        self.assertEqual(meta["license"], DATASET_LICENSE)
        self.assertEqual(meta["source_url"], DATASET_SOURCE_URL)
        self.assertEqual(meta["total_analyses"], 2_048_842)
        self.assertEqual(meta["base_symmetry_analyses"], 2_015_960)
        self.assertIn("not of people", meta["methodology_note"])

        summary = dataset_summary()
        self.assertEqual(len(summary["face_shapes"]), 6)
        self.assertEqual(len(summary["symmetry_bands"]), 7)

    def test_lookup_symmetry_band_boundaries(self) -> None:
        expected_bands = [
            (0.0, "Below 50"),
            (49.99, "Below 50"),
            (50.0, "50 to 59"),
            (59.99, "50 to 59"),
            (60.0, "60 to 69"),
            (75.0, "70 to 79"),
            (85.0, "80 to 89"),
            (92.0, "90 to 94"),
            (95.0, "95 to 100"),
            (100.0, "95 to 100"),
        ]
        for score, expected in expected_bands:
            with self.subTest(score=score):
                res = lookup_symmetry_band(score)
                self.assertEqual(res["band"], expected)
                self.assertAlmostEqual(
                    res["at_or_below_band_percent"] + res["above_band_percent"],
                    100.0,
                    places=2,
                )

        top = lookup_symmetry_band(98.0)
        self.assertEqual(top["above_band_percent"], 0.0)
        bottom = lookup_symmetry_band(25.0)
        self.assertEqual(bottom["below_band_percent"], 0.0)

    def test_lookup_symmetry_band_validation(self) -> None:
        for bad in (-0.1, 100.1, math.nan, math.inf, True, False, "80"):
            with self.assertRaises(ValueError):
                lookup_symmetry_band(bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
