"""Unit tests for Apache Arrow, Parquet, Feather, and vectorized pyarrow.compute support."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

try:
    import pyarrow as pa
    import pyarrow.compute as pc

    HAS_PYARROW = True
except ImportError:
    HAS_PYARROW = False

import face_proportions_stats as fps
from face_proportions_stats.arrow_io import (
    DATASET_FILESTEMS,
    DATASET_NAMES,
    compute_proportions_arrow,
    export_all_datasets,
    get_arrow_schema,
    load_bundled_feather,
    load_bundled_parquet,
    read_arrow_stream,
    read_feather,
    read_parquet,
    to_arrow_table,
    write_arrow_stream,
    write_feather,
    write_parquet,
)
from face_proportions_stats.cli import main as cli_main


@unittest.skipUnless(HAS_PYARROW, "pyarrow optional dependency not installed")
class TestArrowIO(unittest.TestCase):
    def test_schemas_and_metadata(self) -> None:
        expected_rows = {
            "face_shape_stats": 6,
            "face_shape_monthly": 18,
            "symmetry_bands": 7,
            "classification_paths": 81,
        }
        for name, row_count in expected_rows.items():
            with self.subTest(dataset=name):
                schema = get_arrow_schema(name)
                table = to_arrow_table(name)
                self.assertEqual(table.num_rows, row_count)
                self.assertEqual(table.schema, schema)
                meta = {k.decode(): v.decode() for k, v in (schema.metadata or {}).items()}
                self.assertEqual(meta["doi"], fps.DATASET_DOI)
                self.assertEqual(meta["dataset_name"], name)
                if name != "classification_paths":
                    self.assertEqual(meta["license"], "CC-BY-4.0")
                else:
                    self.assertEqual(meta["license"], "MIT")

    def test_bundled_parquet_and_feather_match_tables(self) -> None:
        for name in DATASET_NAMES:
            with self.subTest(dataset=name):
                expected = to_arrow_table(name)
                pq_tbl = load_bundled_parquet(name)
                ft_tbl = load_bundled_feather(name)
                self.assertTrue(pq_tbl.equals(expected))
                self.assertTrue(ft_tbl.equals(expected))

        # Column projection on bundled assets
        proj = load_bundled_parquet("face_shape_stats", columns=["face_shape", "analyses"])
        self.assertEqual(proj.column_names, ["face_shape", "analyses"])
        self.assertEqual(pc.sum(proj["analyses"]).as_py(), 2_048_842)

        monthly = load_bundled_feather("face_shape_monthly")
        self.assertEqual(pc.sum(monthly["analyses"]).as_py(), 2_048_842)

        sym = load_bundled_parquet("symmetry_bands")
        self.assertEqual(pc.sum(sym["analyses"]).as_py(), 2_015_960)

    def test_parquet_feather_and_ipc_stream_roundtrips(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            for name in DATASET_NAMES:
                expected = to_arrow_table(name)

                pq_path = write_parquet(tmp / f"{name}.parquet", dataset=name)
                loaded_pq = read_parquet(pq_path, validate_schema=True, dataset=name)
                self.assertTrue(loaded_pq.equals(expected))

                ft_path = write_feather(tmp / f"{name}.feather", dataset=name, compression="lz4")
                loaded_ft = read_feather(ft_path)
                self.assertTrue(loaded_ft.equals(expected))

                stream_path = tmp / f"{name}.arrows"
                n_rows = write_arrow_stream(stream_path, dataset=name)
                self.assertEqual(n_rows, expected.num_rows)
                loaded_stream = read_arrow_stream(stream_path)
                self.assertTrue(loaded_stream.equals(expected))

            # In-memory BytesIO stream round-trip
            buf = io.BytesIO()
            write_arrow_stream(buf, dataset="symmetry_bands")
            loaded_bytes = read_arrow_stream(buf.getvalue())
            self.assertTrue(loaded_bytes.equals(to_arrow_table("symmetry_bands")))

    def test_schema_validation_mismatch_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            pq_path = write_parquet(Path(tmpdir) / "shapes.parquet", dataset="face_shape_stats")
            with self.assertRaises(ValueError):
                read_parquet(pq_path, validate_schema=True, dataset="symmetry_bands")
            with self.assertRaises(ValueError):
                read_parquet(pq_path, validate_schema=True)

    def test_compute_proportions_arrow_parity_with_scalar(self) -> None:
        # Exhaustive grid crossing every ratio threshold and jaw corner
        lengths = [15.0, 16.8, 19.0, 21.5]
        cheekbones = [14.0]
        foreheads = [11.5, 13.0, 14.2]
        jaws = [10.0, 11.6, 13.0]
        corners = ["rounded", "in_between", "angular"]

        rows_l, rows_c, rows_f, rows_j, rows_corner = [], [], [], [], []
        expected_codes, expected_shapes = [], []
        expected_ltw, expected_ftc, expected_jtc, expected_ftj = [], [], [], []

        for l_val in lengths:
            for c_val in cheekbones:
                for f_val in foreheads:
                    for j_val in jaws:
                        for corner in corners:
                            scalar = fps.compute_proportions(
                                face_length=l_val,
                                cheekbone_width=c_val,
                                forehead_width=f_val,
                                jaw_width=j_val,
                                jaw_corner=corner,
                            )
                            rows_l.append(l_val)
                            rows_c.append(c_val)
                            rows_f.append(f_val)
                            rows_j.append(j_val)
                            rows_corner.append(corner)
                            expected_codes.append(scalar["proportion_code"])
                            expected_shapes.append(scalar["estimated_shape"])
                            expected_ltw.append(scalar["ratios"]["length_to_width"])
                            expected_ftc.append(scalar["ratios"]["forehead_to_cheekbone"])
                            expected_jtc.append(scalar["ratios"]["jaw_to_cheekbone"])
                            expected_ftj.append(scalar["ratios"]["forehead_to_jaw"])

        input_tbl = pa.table(
            {
                "face_length": rows_l,
                "cheekbone_width": rows_c,
                "forehead_width": rows_f,
                "jaw_width": rows_j,
                "jaw_corner": rows_corner,
            }
        )
        result = compute_proportions_arrow(input_tbl)
        self.assertEqual(result.num_rows, len(expected_codes))
        self.assertEqual(result["proportion_code"].to_pylist(), expected_codes)
        self.assertEqual(result["estimated_shape"].to_pylist(), expected_shapes)

        for a, b in zip(result["length_to_width"].to_pylist(), expected_ltw):
            self.assertAlmostEqual(a, b, places=4)
        for a, b in zip(result["forehead_to_cheekbone"].to_pylist(), expected_ftc):
            self.assertAlmostEqual(a, b, places=4)
        for a, b in zip(result["jaw_to_cheekbone"].to_pylist(), expected_jtc):
            self.assertAlmostEqual(a, b, places=4)
        for a, b in zip(result["forehead_to_jaw"].to_pylist(), expected_ftj):
            self.assertAlmostEqual(a, b, places=4)

        # Also works on RecordBatch without jaw_corner column
        rb = pa.RecordBatch.from_pydict(
            {
                "face_length": [19.0],
                "cheekbone_width": [14.0],
                "forehead_width": [13.0],
                "jaw_width": [11.8],
            }
        )
        rb_out = compute_proportions_arrow(rb)
        self.assertEqual(rb_out["estimated_shape"].to_pylist(), ["oval"])

    def test_compute_proportions_arrow_validation(self) -> None:
        with self.assertRaises(ValueError):
            compute_proportions_arrow(pa.table({"face_length": [19.0]}))
        with self.assertRaises(ValueError):
            compute_proportions_arrow(
                pa.table(
                    {
                        "face_length": [-1.0],
                        "cheekbone_width": [14.0],
                        "forehead_width": [13.0],
                        "jaw_width": [11.8],
                    }
                )
            )
        with self.assertRaises(ValueError):
            compute_proportions_arrow(
                pa.table(
                    {
                        "face_length": [19.0],
                        "cheekbone_width": [14.0],
                        "forehead_width": [13.0],
                        "jaw_width": [11.8],
                        "jaw_corner": ["sharp"],
                    }
                )
            )

    def test_export_all_and_cli_export_arrow(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "export"
            manifest = export_all_datasets(out_dir)
            self.assertEqual(set(manifest.keys()), set(DATASET_NAMES))
            checksums = (out_dir / "SHA256SUMS.txt").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(checksums), len(DATASET_NAMES) * 2)
            for name in DATASET_NAMES:
                stem = DATASET_FILESTEMS[name]
                self.assertTrue((out_dir / f"{stem}.parquet").is_file())
                self.assertTrue((out_dir / f"{stem}.feather").is_file())

            # Test CLI export-arrow
            cli_dir = Path(tmpdir) / "cli_export"
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                rc = cli_main(
                    [
                        "export-arrow",
                        "--output-dir",
                        str(cli_dir),
                        "--dataset",
                        "face_shape_stats",
                        "--format",
                        "parquet",
                        "--json",
                    ]
                )
            self.assertEqual(rc, 0)
            parsed = json.loads(stdout.getvalue())
            self.assertIn("face_shape_stats", parsed)
            self.assertIn("parquet", parsed["face_shape_stats"]["files"])


class TestArrowMissingDependencyBehavior(unittest.TestCase):
    @unittest.skipIf(HAS_PYARROW, "Runs only when pyarrow is not installed")
    def test_clear_import_error_without_pyarrow(self) -> None:
        with self.assertRaises(ImportError) as ctx:
            to_arrow_table("face_shape_stats")
        self.assertIn("face-proportions-stats[arrow]", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
