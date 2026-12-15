from __future__ import annotations

import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout

from face_proportions_stats.cli import main


class TestCli(unittest.TestCase):
    def _run(self, argv: list[str]) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_ratios_command(self) -> None:
        code, out, _ = self._run(
            ["ratios", "--length", "19", "--cheekbone", "14", "--forehead", "13", "--jaw", "11.8", "--json"]
        )
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertEqual(data["estimated_shape"], "oval")

        code_txt, out_txt, _ = self._run(
            ["ratios", "--length", "19", "--cheekbone", "14", "--forehead", "13", "--jaw", "11.8"]
        )
        self.assertEqual(code_txt, 0)
        self.assertIn("Oval", out_txt)

    def test_thirds_and_symmetry_commands(self) -> None:
        code, out, _ = self._run(["thirds", "--upper", "6", "--middle", "6", "--lower", "6", "--json"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["dominant_third"], "balanced")

        code2, out2, _ = self._run(["symmetry", "4.1:4.0", "6.5:6.5", "--json"])
        self.assertEqual(code2, 0)
        self.assertEqual(json.loads(out2)["pair_count"], 2)

    def test_classify_command(self) -> None:
        code_q, out_q, _ = self._run(["classify", "--list-questions", "--json"])
        self.assertEqual(code_q, 0)
        self.assertEqual(len(json.loads(out_q)), 4)

        code, out, _ = self._run(
            ["classify", "--face-length", "1", "--forehead", "2", "--jaw-width", "2", "--jawline", "1", "--json"]
        )
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["primary_shape"], "heart")

    def test_styles_stats_dataset_commands(self) -> None:
        code, out, _ = self._run(["styles", "oval", "--category", "eyewear", "--json"])
        self.assertEqual(code, 0)
        parsed = json.loads(out)
        self.assertEqual(parsed["shape"], "oval")
        self.assertIn("eyewear", parsed)
        self.assertNotIn("beards", parsed)

        code_s, out_s, _ = self._run(["stats", "--json"])
        self.assertEqual(code_s, 0)
        self.assertEqual(json.loads(out_s)["metadata"]["total_analyses"], 2_048_842)

        code_d, out_d, _ = self._run(["dataset", "--symmetry-score", "82", "--json"])
        self.assertEqual(code_d, 0)
        self.assertEqual(json.loads(out_d)["band"], "80 to 89")

    def test_invalid_inputs_return_nonzero(self) -> None:
        code, _, err = self._run(
            ["ratios", "--length", "-5", "--cheekbone", "14", "--forehead", "13", "--jaw", "12"]
        )
        self.assertEqual(code, 1)
        self.assertIn("Error:", err)

        code2, _, err2 = self._run(["symmetry", "badpair"])
        self.assertEqual(code2, 1)
        self.assertIn("Error:", err2)


if __name__ == "__main__":
    unittest.main()
