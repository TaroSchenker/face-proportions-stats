"""Apache Arrow, Parquet, and Feather (Arrow IPC) dataset I/O and vectorized compute.

This optional module requires ``pyarrow`` (``pip install 'face-proportions-stats[arrow]'``).
Core modules in :mod:`face_proportions_stats` remain zero-dependency.

All bundled aggregate datasets are published under CC-BY 4.0 by The Face Report
(DOI ``10.5281/zenodo.24868025``). All proportion ratios are deterministic geometric
calculations intended for styling guides, visualization, and reproducible data analysis.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import io
from importlib import resources
from pathlib import Path
from typing import Any, BinaryIO, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from .dataset import (
    DATASET_DOI,
    DATASET_DOI_URL,
    DATASET_LICENSE,
    DATASET_LICENSE_URL,
    DATASET_SOURCE_URL,
    METHODOLOGY_NOTE,
    load_face_shape_stats,
    load_symmetry_bands,
)
from .ratios import JAW_CORNER_TO_INDEX
from .styles import all_outcomes

DATASET_NAMES: Tuple[str, ...] = (
    "face_shape_stats",
    "face_shape_monthly",
    "symmetry_bands",
    "classification_paths",
)

DATASET_FILESTEMS: Dict[str, str] = {
    "face_shape_stats": "face-shape-statistics-2026-08-01-to-2026-10-31-v1",
    "face_shape_monthly": "face-shape-monthly-2026-08-01-to-2026-10-31-v1",
    "symmetry_bands": "symmetry-score-bands-2026-08-01-to-2026-10-31-v1",
    "classification_paths": "face-shape-classification-paths-v1",
}

_DATASET_SET = frozenset(DATASET_NAMES)
_VALID_FORMATS = frozenset(("parquet", "feather"))
_VALID_COMPRESSIONS = frozenset(("zstd", "snappy", "gzip", "lz4", "uncompressed", "none"))


def _require_pyarrow() -> Tuple[Any, Any, Any, Any]:
    """Import pyarrow submodules lazily so core package stays zero-dependency."""
    try:
        import pyarrow as pa
        import pyarrow.compute as pc
        import pyarrow.feather as feather
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError(
            "pyarrow is required for Apache Arrow, Parquet, and Feather operations. "
            "Install it with: pip install 'face-proportions-stats[arrow]'"
        ) from exc
    return pa, pc, pq, feather


def _normalize_dataset_name(dataset: str) -> str:
    if not isinstance(dataset, str):
        raise ValueError(
            f"dataset must be a string; expected one of {', '.join(DATASET_NAMES)}"
        )
    cleaned = dataset.strip().lower().replace("-", "_")
    if cleaned not in _DATASET_SET:
        raise ValueError(
            f"Unknown dataset {dataset!r}; expected one of {', '.join(DATASET_NAMES)}"
        )
    return cleaned


def _schema_metadata(dataset: str) -> Dict[bytes, bytes]:
    from . import __version__

    license_str = "MIT" if dataset == "classification_paths" else DATASET_LICENSE
    license_url = (
        "https://opensource.org/licenses/MIT"
        if dataset == "classification_paths"
        else DATASET_LICENSE_URL
    )
    meta = {
        "dataset_name": dataset,
        "title": "The Face Report — Facial Proportion & Symmetry Reference Dataset",
        "publisher": "The Face Report (Known by One, LLC)",
        "license": license_str,
        "license_url": license_url,
        "doi": DATASET_DOI,
        "doi_url": DATASET_DOI_URL,
        "source_url": DATASET_SOURCE_URL,
        "documentation_url": "https://docs.thefacereport.com/",
        "methodology_note": METHODOLOGY_NOTE,
        "package_name": "face-proportions-stats",
        "package_version": __version__,
    }
    return {k.encode("utf-8"): v.encode("utf-8") for k, v in meta.items()}


def get_arrow_schema(dataset: str = "face_shape_stats") -> Any:
    """Return the explicit typed :class:`pyarrow.Schema` for a bundled dataset.

    Parameters
    ----------
    dataset : str, default ``"face_shape_stats"``
        One of ``"face_shape_stats"``, ``"face_shape_monthly"``,
        ``"symmetry_bands"``, or ``"classification_paths"``.

    Returns
    -------
    pyarrow.Schema
        Explicit Arrow schema with non-nullable typed fields and CC-BY 4.0 / DOI
        provenance metadata.
    """
    pa, _, _, _ = _require_pyarrow()
    name = _normalize_dataset_name(dataset)
    meta = _schema_metadata(name)

    if name == "face_shape_stats":
        return pa.schema(
            [
                pa.field("period_start_utc", pa.date32(), nullable=False),
                pa.field("period_end_utc", pa.date32(), nullable=False),
                pa.field("face_shape", pa.string(), nullable=False),
                pa.field("shape_slug", pa.string(), nullable=False),
                pa.field("analyses", pa.int64(), nullable=False),
                pa.field("share_percent", pa.float64(), nullable=False),
                pa.field("denominator_analyses", pa.int64(), nullable=False),
                pa.field("analyses_august", pa.int64(), nullable=False),
                pa.field("analyses_september", pa.int64(), nullable=False),
                pa.field("analyses_october", pa.int64(), nullable=False),
                pa.field("engine_version", pa.string(), nullable=False),
                pa.field("extracted_utc", pa.date32(), nullable=False),
            ],
            metadata=meta,
        )

    if name == "face_shape_monthly":
        return pa.schema(
            [
                pa.field("month", pa.string(), nullable=False),
                pa.field("month_start_utc", pa.date32(), nullable=False),
                pa.field("face_shape", pa.string(), nullable=False),
                pa.field("shape_slug", pa.string(), nullable=False),
                pa.field("analyses", pa.int64(), nullable=False),
                pa.field("monthly_total_analyses", pa.int64(), nullable=False),
                pa.field("monthly_share_percent", pa.float64(), nullable=False),
                pa.field("engine_version", pa.string(), nullable=False),
                pa.field("extracted_utc", pa.date32(), nullable=False),
            ],
            metadata=meta,
        )

    if name == "symmetry_bands":
        return pa.schema(
            [
                pa.field("period_start_utc", pa.date32(), nullable=False),
                pa.field("period_end_utc", pa.date32(), nullable=False),
                pa.field("symmetry_score_band", pa.string(), nullable=False),
                pa.field("min_score", pa.float64(), nullable=False),
                pa.field("max_score", pa.float64(), nullable=False),
                pa.field("analyses", pa.int64(), nullable=False),
                pa.field("share_percent", pa.float64(), nullable=False),
                pa.field("cumulative_analyses", pa.int64(), nullable=False),
                pa.field("cumulative_share_percent", pa.float64(), nullable=False),
                pa.field(
                    "base_analyses_with_stored_symmetry_count",
                    pa.int64(),
                    nullable=False,
                ),
                pa.field("engine_version", pa.string(), nullable=False),
                pa.field("extracted_utc", pa.date32(), nullable=False),
            ],
            metadata=meta,
        )

    return pa.schema(
        [
            pa.field("code", pa.string(), nullable=False),
            pa.field("face_length_bucket", pa.int8(), nullable=False),
            pa.field("forehead_bucket", pa.int8(), nullable=False),
            pa.field("jaw_width_bucket", pa.int8(), nullable=False),
            pa.field("jawline_bucket", pa.int8(), nullable=False),
            pa.field("primary_shape", pa.string(), nullable=False),
            pa.field("candidate_shapes", pa.list_(pa.string()), nullable=False),
            pa.field("candidate_count", pa.int8(), nullable=False),
        ],
        metadata=meta,
    )


def _parse_iso_date(value: str) -> _dt.date:
    return _dt.date.fromisoformat(value)


def to_arrow_table(dataset: str = "face_shape_stats") -> Any:
    """Build a typed :class:`pyarrow.Table` from the bundled reference dataset.

    Parameters
    ----------
    dataset : str, default ``"face_shape_stats"``
        Dataset identifier in :data:`DATASET_NAMES`.

    Returns
    -------
    pyarrow.Table
        In-memory columnar Arrow table conforming to :func:`get_arrow_schema`.
    """
    pa, _, _, _ = _require_pyarrow()
    name = _normalize_dataset_name(dataset)
    schema = get_arrow_schema(name)

    if name == "face_shape_stats":
        rows = load_face_shape_stats()
        columns = {
            "period_start_utc": [_parse_iso_date(r.period_start_utc) for r in rows],
            "period_end_utc": [_parse_iso_date(r.period_end_utc) for r in rows],
            "face_shape": [r.face_shape for r in rows],
            "shape_slug": [r.shape_slug for r in rows],
            "analyses": [r.analyses for r in rows],
            "share_percent": [r.share_percent for r in rows],
            "denominator_analyses": [r.denominator_analyses for r in rows],
            "analyses_august": [r.analyses_august for r in rows],
            "analyses_september": [r.analyses_september for r in rows],
            "analyses_october": [r.analyses_october for r in rows],
            "engine_version": [r.engine_version for r in rows],
            "extracted_utc": [_parse_iso_date(r.extracted_utc) for r in rows],
        }
        return pa.table(columns, schema=schema)

    if name == "face_shape_monthly":
        rows = load_face_shape_stats()
        month_specs = (
            ("2026-08", _dt.date(2026, 8, 1), "analyses_august"),
            ("2026-09", _dt.date(2026, 9, 1), "analyses_september"),
            ("2026-10", _dt.date(2026, 10, 1), "analyses_october"),
        )
        records: Dict[str, List[Any]] = {field.name: [] for field in schema}
        for label, month_date, attr in month_specs:
            month_total = sum(getattr(r, attr) for r in rows)
            for r in rows:
                count = int(getattr(r, attr))
                records["month"].append(label)
                records["month_start_utc"].append(month_date)
                records["face_shape"].append(r.face_shape)
                records["shape_slug"].append(r.shape_slug)
                records["analyses"].append(count)
                records["monthly_total_analyses"].append(month_total)
                records["monthly_share_percent"].append(round(count / month_total * 100.0, 4))
                records["engine_version"].append(r.engine_version)
                records["extracted_utc"].append(_parse_iso_date(r.extracted_utc))
        return pa.table(records, schema=schema)

    if name == "symmetry_bands":
        bands = load_symmetry_bands()
        columns = {
            "period_start_utc": [_parse_iso_date(b.period_start_utc) for b in bands],
            "period_end_utc": [_parse_iso_date(b.period_end_utc) for b in bands],
            "symmetry_score_band": [b.symmetry_score_band for b in bands],
            "min_score": [b.min_score for b in bands],
            "max_score": [b.max_score for b in bands],
            "analyses": [b.analyses for b in bands],
            "share_percent": [b.share_percent for b in bands],
            "cumulative_analyses": [b.cumulative_analyses for b in bands],
            "cumulative_share_percent": [b.cumulative_share_percent for b in bands],
            "base_analyses_with_stored_symmetry_count": [
                b.base_analyses_with_stored_symmetry_count for b in bands
            ],
            "engine_version": [b.engine_version for b in bands],
            "extracted_utc": [_parse_iso_date(b.extracted_utc) for b in bands],
        }
        return pa.table(columns, schema=schema)

    outcomes = all_outcomes()
    sorted_codes = sorted(outcomes.keys())
    columns = {
        "code": sorted_codes,
        "face_length_bucket": [int(c[0]) for c in sorted_codes],
        "forehead_bucket": [int(c[1]) for c in sorted_codes],
        "jaw_width_bucket": [int(c[2]) for c in sorted_codes],
        "jawline_bucket": [int(c[3]) for c in sorted_codes],
        "primary_shape": [outcomes[c][0] for c in sorted_codes],
        "candidate_shapes": [list(outcomes[c]) for c in sorted_codes],
        "candidate_count": [len(outcomes[c]) for c in sorted_codes],
    }
    return pa.table(columns, schema=schema)


def load_bundled_parquet(
    dataset: str = "face_shape_stats",
    *,
    columns: Optional[Sequence[str]] = None,
) -> Any:
    """Read a bundled Apache Parquet dataset directly from package data.

    Parameters
    ----------
    dataset : str, default ``"face_shape_stats"``
        Dataset identifier in :data:`DATASET_NAMES`.
    columns : sequence of str, optional
        Optional subset of column names to project during Parquet reading.

    Returns
    -------
    pyarrow.Table
        Table loaded via :func:`pyarrow.parquet.read_table`.
    """
    pa, _, pq, _ = _require_pyarrow()
    name = _normalize_dataset_name(dataset)
    filename = f"{DATASET_FILESTEMS[name]}.parquet"
    raw = (
        resources.files("face_proportions_stats.data.arrow")
        .joinpath(filename)
        .read_bytes()
    )
    return pq.read_table(pa.BufferReader(raw), columns=list(columns) if columns else None)


def load_bundled_feather(
    dataset: str = "face_shape_stats",
    *,
    columns: Optional[Sequence[str]] = None,
) -> Any:
    """Read a bundled Apache Arrow IPC (Feather v2) dataset directly from package data.

    Parameters
    ----------
    dataset : str, default ``"face_shape_stats"``
        Dataset identifier in :data:`DATASET_NAMES`.
    columns : sequence of str, optional
        Optional subset of column names to project during Feather reading.

    Returns
    -------
    pyarrow.Table
        Table loaded via :func:`pyarrow.feather.read_table`.
    """
    pa, _, _, feather = _require_pyarrow()
    name = _normalize_dataset_name(dataset)
    filename = f"{DATASET_FILESTEMS[name]}.feather"
    raw = (
        resources.files("face_proportions_stats.data.arrow")
        .joinpath(filename)
        .read_bytes()
    )
    return feather.read_table(pa.BufferReader(raw), columns=list(columns) if columns else None)


def write_parquet(
    path: Union[str, Path],
    dataset: str = "face_shape_stats",
    *,
    table: Optional[Any] = None,
    compression: str = "zstd",
) -> Path:
    """Write a dataset or custom :class:`pyarrow.Table` to an Apache Parquet file.

    Parameters
    ----------
    path : str or pathlib.Path
        Destination ``.parquet`` file path (parent directories are created if absent).
    dataset : str, default ``"face_shape_stats"``
        Bundled dataset to export when ``table`` is ``None``.
    table : pyarrow.Table, optional
        Custom Arrow table to serialize instead of loading a bundled dataset.
    compression : str, default ``"zstd"``
        Parquet compression codec (``"zstd"``, ``"snappy"``, ``"gzip"``, ``"lz4"``,
        or ``"none"`` / ``"uncompressed"``).

    Returns
    -------
    pathlib.Path
        Resolved path to the written Parquet file.
    """
    _, _, pq, _ = _require_pyarrow()
    comp = compression.strip().lower()
    if comp not in _VALID_COMPRESSIONS:
        raise ValueError(f"Unsupported compression {compression!r}")
    pq_comp = "NONE" if comp in ("none", "uncompressed") else comp

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tbl = table if table is not None else to_arrow_table(dataset)
    pq.write_table(tbl, target, compression=pq_comp, write_statistics=True)
    return target


def read_parquet(
    path: Union[str, Path],
    *,
    columns: Optional[Sequence[str]] = None,
    validate_schema: bool = False,
    dataset: Optional[str] = None,
) -> Any:
    """Read an Apache Parquet file into a :class:`pyarrow.Table`.

    Parameters
    ----------
    path : str or pathlib.Path
        Source ``.parquet`` file path.
    columns : sequence of str, optional
        Optional subset of columns to read.
    validate_schema : bool, default ``False``
        When ``True``, verify that column names and Arrow types match
        :func:`get_arrow_schema` for ``dataset`` (required if ``validate_schema=True``).
    dataset : str, optional
        Expected dataset name when ``validate_schema=True``.

    Returns
    -------
    pyarrow.Table
        Loaded Arrow table.
    """
    _, _, pq, _ = _require_pyarrow()
    tbl = pq.read_table(Path(path), columns=list(columns) if columns else None)
    if validate_schema:
        if dataset is None:
            raise ValueError("dataset must be specified when validate_schema=True")
        expected = get_arrow_schema(dataset)
        if columns:
            expected = expected.select(list(columns))
        if tbl.schema.names != expected.names or [f.type for f in tbl.schema] != [
            f.type for f in expected
        ]:
            raise ValueError(
                f"Parquet schema mismatch for {dataset!r}: "
                f"expected {expected.names}, got {tbl.schema.names}"
            )
    return tbl


def write_feather(
    path: Union[str, Path],
    dataset: str = "face_shape_stats",
    *,
    table: Optional[Any] = None,
    compression: str = "zstd",
) -> Path:
    """Write a dataset or custom :class:`pyarrow.Table` to Arrow IPC (Feather v2).

    Parameters
    ----------
    path : str or pathlib.Path
        Destination ``.feather`` (or ``.arrow``) file path.
    dataset : str, default ``"face_shape_stats"``
        Bundled dataset to export when ``table`` is ``None``.
    table : pyarrow.Table, optional
        Custom Arrow table to serialize instead of loading a bundled dataset.
    compression : str, default ``"zstd"``
        Feather v2 compression codec (``"zstd"``, ``"lz4"``, or ``"uncompressed"``).

    Returns
    -------
    pathlib.Path
        Resolved path to the written Feather file.
    """
    _, _, _, feather = _require_pyarrow()
    comp = compression.strip().lower()
    if comp in ("none", "uncompressed"):
        feather_comp = "uncompressed"
    elif comp in ("zstd", "lz4"):
        feather_comp = comp
    else:
        raise ValueError(
            f"Feather supports 'zstd', 'lz4', or 'uncompressed'; got {compression!r}"
        )

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tbl = table if table is not None else to_arrow_table(dataset)
    feather.write_feather(tbl, target, compression=feather_comp, version=2)
    return target


def read_feather(
    path: Union[str, Path],
    *,
    columns: Optional[Sequence[str]] = None,
    memory_map: bool = True,
) -> Any:
    """Read an Apache Arrow IPC (Feather v2) file into a :class:`pyarrow.Table`."""
    _, _, _, feather = _require_pyarrow()
    return feather.read_table(
        Path(path),
        columns=list(columns) if columns else None,
        memory_map=memory_map,
    )


def write_arrow_stream(
    target: Union[str, Path, BinaryIO],
    dataset: str = "face_shape_stats",
    *,
    table: Optional[Any] = None,
) -> int:
    """Serialize a dataset as an Apache Arrow IPC stream (zero-copy wire format).

    Parameters
    ----------
    target : str, pathlib.Path, or binary file-like object
        Destination path or writable binary stream (for example :class:`io.BytesIO`).
    dataset : str, default ``"face_shape_stats"``
        Bundled dataset to serialize when ``table`` is ``None``.
    table : pyarrow.Table, optional
        Custom Arrow table to serialize.

    Returns
    -------
    int
        Number of rows written to the IPC stream.
    """
    pa, _, _, _ = _require_pyarrow()
    tbl = table if table is not None else to_arrow_table(dataset)

    if isinstance(target, (str, Path)):
        out_path = Path(target)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with pa.OSFile(str(out_path), "wb") as sink:
            with pa.ipc.new_stream(sink, tbl.schema) as writer:
                writer.write_table(tbl)
        return int(tbl.num_rows)

    sink_buf = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink_buf, tbl.schema) as writer:
        writer.write_table(tbl)
    target.write(sink_buf.getvalue().to_pybytes())
    return int(tbl.num_rows)


def read_arrow_stream(source: Union[str, Path, bytes, BinaryIO]) -> Any:
    """Deserialize an Apache Arrow IPC stream from a path, bytes, or binary stream."""
    pa, _, _, _ = _require_pyarrow()
    if isinstance(source, (str, Path)):
        with pa.memory_map(str(source), "rb") as mapped:
            with pa.ipc.open_stream(mapped) as reader:
                return reader.read_all()
    if isinstance(source, (bytes, bytearray, memoryview)):
        with pa.ipc.open_stream(pa.BufferReader(bytes(source))) as reader:
            return reader.read_all()
    raw = source.read()
    with pa.ipc.open_stream(pa.BufferReader(raw)) as reader:
        return reader.read_all()


def compute_proportions_arrow(data: Any) -> Any:
    """Vectorized facial-proportion ratio & shape estimator powered by ``pyarrow.compute``.

    Accepts a :class:`pyarrow.Table`, :class:`pyarrow.RecordBatch`, or any object
    implementing the Arrow PyCapsule interface (``__arrow_c_stream__`` or
    ``__arrow_c_array__``, including DuckDB, Polars, and pandas Arrow backends).

    Required input columns (strictly positive finite numbers):
    ``face_length``, ``cheekbone_width``, ``forehead_width``, ``jaw_width``.

    Optional input column:
    ``jaw_corner`` with values ``"rounded"``, ``"in_between"`` (default), or ``"angular"``.

    Returns
    -------
    pyarrow.Table
        Copy of the input table with appended columns: ``length_to_width``,
        ``forehead_to_cheekbone``, ``jaw_to_cheekbone``, ``forehead_to_jaw``,
        ``proportion_code``, and ``estimated_shape``.
    """
    pa, pc, _, _ = _require_pyarrow()

    if isinstance(data, pa.Table):
        table = data
    elif isinstance(data, pa.RecordBatch):
        table = pa.Table.from_batches([data])
    elif hasattr(data, "__arrow_c_stream__") or hasattr(data, "__arrow_c_array__"):
        table = pa.table(data)
    else:
        raise TypeError(
            "data must be a pyarrow.Table, pyarrow.RecordBatch, or Arrow PyCapsule object"
        )

    required = ("face_length", "cheekbone_width", "forehead_width", "jaw_width")
    missing = [col for col in required if col not in table.column_names]
    if missing:
        raise ValueError(f"Missing required column(s): {', '.join(missing)}")

    numeric: Dict[str, Any] = {}
    for col in required:
        arr = pc.cast(table[col].combine_chunks(), pa.float64())
        if arr.null_count > 0:
            raise ValueError(f"Column {col!r} contains null values")
        if table.num_rows > 0:
            valid_finite = pc.all(pc.is_finite(arr)).as_py()
            valid_pos = pc.all(pc.greater(arr, 0.0)).as_py()
            if not (valid_finite and valid_pos):
                raise ValueError(f"Column {col!r} must contain only finite positive numbers (> 0)")
        numeric[col] = arr

    n = table.num_rows
    if "jaw_corner" in table.column_names:
        raw_corner = table["jaw_corner"].combine_chunks()
        if raw_corner.null_count > 0:
            raw_corner = pc.fill_null(raw_corner, "in_between")
        norm_corner = pc.utf8_lower(pc.utf8_trim_whitespace(pc.cast(raw_corner, pa.string())))
        norm_corner = pc.replace_substring(norm_corner, "-", "_")
        norm_corner = pc.replace_substring(norm_corner, " ", "_")
        valid_corners = pa.array(list(JAW_CORNER_TO_INDEX.keys()), type=pa.string())
        corner_idx = pc.index_in(norm_corner, value_set=valid_corners)
        if corner_idx.null_count > 0:
            raise ValueError(
                "Invalid value in 'jaw_corner'; expected 'rounded', 'in_between', or 'angular'"
            )
        q3 = pc.cast(corner_idx, pa.int8())
    else:
        q3 = pa.array([1] * n, type=pa.int8())

    ltw = pc.divide(numeric["face_length"], numeric["cheekbone_width"])
    ftc = pc.divide(numeric["forehead_width"], numeric["cheekbone_width"])
    jtc = pc.divide(numeric["jaw_width"], numeric["cheekbone_width"])
    ftj = pc.divide(numeric["forehead_width"], numeric["jaw_width"])

    zero = pa.scalar(0, type=pa.int8())
    one = pa.scalar(1, type=pa.int8())
    two = pa.scalar(2, type=pa.int8())

    q0 = pc.if_else(pc.less(ltw, 1.20), zero, pc.if_else(pc.less(ltw, 1.50), one, two))
    q1 = pc.if_else(pc.less(ftc, 0.88), zero, pc.if_else(pc.less(ftc, 0.98), one, two))
    q2 = pc.if_else(
        pc.greater_equal(jtc, 0.90), zero, pc.if_else(pc.greater_equal(jtc, 0.78), one, two)
    )

    codes = pc.binary_join_element_wise(
        pc.cast(q0, pa.string()),
        pc.cast(q1, pa.string()),
        pc.cast(q2, pa.string()),
        pc.cast(q3, pa.string()),
        "",
    )

    outcomes = all_outcomes()
    sorted_codes = sorted(outcomes.keys())
    code_keys = pa.array(sorted_codes, type=pa.string())
    primary_shapes = pa.array([outcomes[c][0] for c in sorted_codes], type=pa.string())
    lookup_indices = pc.index_in(codes, value_set=code_keys)
    estimated_shape = pc.take(primary_shapes, lookup_indices)

    out = table
    new_cols = [
        ("length_to_width", pc.round(ltw, 4)),
        ("forehead_to_cheekbone", pc.round(ftc, 4)),
        ("jaw_to_cheekbone", pc.round(jtc, 4)),
        ("forehead_to_jaw", pc.round(ftj, 4)),
        ("proportion_code", codes),
        ("estimated_shape", estimated_shape),
    ]
    for col_name, col_arr in new_cols:
        if col_name in out.column_names:
            idx = out.schema.get_field_index(col_name)
            out = out.set_column(idx, col_name, col_arr)
        else:
            out = out.append_column(col_name, col_arr)
    return out


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def export_all_datasets(
    output_dir: Union[str, Path],
    *,
    datasets: Optional[Iterable[str]] = None,
    formats: Sequence[str] = ("parquet", "feather"),
    compression: str = "zstd",
    write_checksums: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """Export bundled reference datasets to Apache Parquet and/or Arrow IPC (Feather).

    Parameters
    ----------
    output_dir : str or pathlib.Path
        Directory where exported files (and optional ``SHA256SUMS.txt``) are written.
    datasets : iterable of str, optional
        Subset of :data:`DATASET_NAMES` to export; defaults to all four datasets.
    formats : sequence of str, default ``("parquet", "feather")``
        Output formats to write (any non-empty subset of ``"parquet"`` and ``"feather"``).
    compression : str, default ``"zstd"``
        Compression codec passed to the Arrow writers.
    write_checksums : bool, default ``True``
        When ``True``, write a ``SHA256SUMS.txt`` verification manifest in ``output_dir``.

    Returns
    -------
    dict
        Mapping of dataset name to written file paths, byte sizes, row counts, and SHA-256 digests.
    """
    _require_pyarrow()
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    selected = (
        tuple(_normalize_dataset_name(d) for d in datasets)
        if datasets is not None
        else DATASET_NAMES
    )
    fmt_list = tuple(f.strip().lower() for f in formats)
    if not fmt_list or any(f not in _VALID_FORMATS for f in fmt_list):
        raise ValueError(f"formats must be a non-empty subset of {sorted(_VALID_FORMATS)}")

    manifest: Dict[str, Dict[str, Any]] = {}
    checksum_lines: List[str] = []

    for name in selected:
        table = to_arrow_table(name)
        stem = DATASET_FILESTEMS[name]
        entry: Dict[str, Any] = {"rows": int(table.num_rows), "columns": table.column_names, "files": {}}
        for fmt in fmt_list:
            out_path = target_dir / f"{stem}.{fmt}"
            if fmt == "parquet":
                write_parquet(out_path, name, table=table, compression=compression)
            else:
                write_feather(out_path, name, table=table, compression=compression)
            digest = _sha256_file(out_path)
            entry["files"][fmt] = {
                "path": str(out_path),
                "filename": out_path.name,
                "bytes": out_path.stat().st_size,
                "sha256": digest,
            }
            checksum_lines.append(f"{digest}  {out_path.name}")
        manifest[name] = entry

    if write_checksums:
        checksums_path = target_dir / "SHA256SUMS.txt"
        checksums_path.write_text("\n".join(sorted(checksum_lines)) + "\n", encoding="utf-8")

    return manifest
