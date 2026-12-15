"""Bundled CC-BY 4.0 aggregate reference dataset loader (2,048,842 analyses, Aug-Oct 2026)."""

from __future__ import annotations

import csv
import io
import math
from dataclasses import asdict, dataclass
from importlib import resources
from typing import Any, Dict, List, Optional, Tuple

from .styles import normalize_shape

FACE_SHAPE_CSV = "face-shape-statistics-2026-08-01-to-2026-10-31-v1.csv"
SYMMETRY_BANDS_CSV = "symmetry-score-bands-2026-08-01-to-2026-10-31-v1.csv"

DATASET_DOI = "10.5281/zenodo.24868025"
DATASET_DOI_URL = f"https://doi.org/{DATASET_DOI}"
DATASET_SOURCE_URL = "https://thefacereport.com/guides/face-shape-statistics"
DATASET_LICENSE = "CC-BY-4.0"
DATASET_LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/"
METHODOLOGY_NOTE = (
    "Shares are of face shape analyses run on The Face Report, not of people: "
    "someone who ran the tool twice is counted twice, and the people who use "
    "the site are not a sample of any population."
)

_BAND_BOUNDS: Dict[str, Tuple[float, float]] = {
    "Below 50": (0.0, 50.0),
    "50 to 59": (50.0, 60.0),
    "60 to 69": (60.0, 70.0),
    "70 to 79": (70.0, 80.0),
    "80 to 89": (80.0, 90.0),
    "90 to 94": (90.0, 95.0),
    "95 to 100": (95.0, 100.0),
}


@dataclass(frozen=True)
class FaceShapeStat:
    """Single face-shape row from the Aug 1 - Oct 31, 2026 reference dataset."""

    period_start_utc: str
    period_end_utc: str
    face_shape: str
    shape_slug: str
    analyses: int
    share_percent: float
    denominator_analyses: int
    analyses_august: int
    analyses_september: int
    analyses_october: int
    engine_version: str
    extracted_utc: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SymmetryBandStat:
    """Single symmetry-score band row from the Aug 1 - Oct 31, 2026 reference dataset."""

    period_start_utc: str
    period_end_utc: str
    symmetry_score_band: str
    min_score: float
    max_score: float
    analyses: int
    share_percent: float
    cumulative_analyses: int
    cumulative_share_percent: float
    base_analyses_with_stored_symmetry_count: int
    engine_version: str
    extracted_utc: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _read_csv_rows(filename: str) -> List[Dict[str, str]]:
    text = (
        resources.files("face_proportions_stats.data")
        .joinpath(filename)
        .read_text(encoding="utf-8")
    )
    return list(csv.DictReader(io.StringIO(text)))


def load_face_shape_stats() -> List[FaceShapeStat]:
    """Load the bundled 6-row CC-BY 4.0 face-shape distribution table (2,048,842 analyses)."""
    rows = _read_csv_rows(FACE_SHAPE_CSV)
    out: List[FaceShapeStat] = []
    for row in rows:
        label = row["face_shape"].strip()
        out.append(
            FaceShapeStat(
                period_start_utc=row["period_start_utc"].strip(),
                period_end_utc=row["period_end_utc"].strip(),
                face_shape=label,
                shape_slug=label.lower(),
                analyses=int(row["analyses"]),
                share_percent=float(row["share_percent"]),
                denominator_analyses=int(row["denominator_analyses"]),
                analyses_august=int(row["analyses_august"]),
                analyses_september=int(row["analyses_september"]),
                analyses_october=int(row["analyses_october"]),
                engine_version=row["engine_version"].strip(),
                extracted_utc=row["extracted_utc"].strip(),
            )
        )
    return out


def load_symmetry_bands() -> List[SymmetryBandStat]:
    """Load the bundled 7-row CC-BY 4.0 symmetry-score band table (2,015,960 analyses)."""
    rows = _read_csv_rows(SYMMETRY_BANDS_CSV)
    out: List[SymmetryBandStat] = []
    cumulative = 0
    for row in rows:
        band = row["symmetry_score_band"].strip()
        analyses = int(row["analyses"])
        base = int(row["base_analyses_with_stored_symmetry_count"])
        cumulative += analyses
        lo, hi = _BAND_BOUNDS[band]
        out.append(
            SymmetryBandStat(
                period_start_utc=row["period_start_utc"].strip(),
                period_end_utc=row["period_end_utc"].strip(),
                symmetry_score_band=band,
                min_score=lo,
                max_score=hi,
                analyses=analyses,
                share_percent=float(row["share_percent"]),
                cumulative_analyses=cumulative,
                cumulative_share_percent=round(cumulative / base * 100.0, 2),
                base_analyses_with_stored_symmetry_count=base,
                engine_version=row["engine_version"].strip(),
                extracted_utc=row["extracted_utc"].strip(),
            )
        )
    return out


_FACE_SHAPE_STATS: Tuple[FaceShapeStat, ...] = tuple(load_face_shape_stats())
_SYMMETRY_BANDS: Tuple[SymmetryBandStat, ...] = tuple(load_symmetry_bands())


def dataset_metadata() -> Dict[str, Any]:
    """Return citation, attribution, license, and sample metadata for the bundled CSVs."""
    first_shape = _FACE_SHAPE_STATS[0]
    first_sym = _SYMMETRY_BANDS[0]
    return {
        "title": "The Face Report — Face Shape & Symmetry Band Aggregate Reference Dataset",
        "publisher": "The Face Report (Known by One, LLC)",
        "license": DATASET_LICENSE,
        "license_url": DATASET_LICENSE_URL,
        "doi": DATASET_DOI,
        "doi_url": DATASET_DOI_URL,
        "source_url": DATASET_SOURCE_URL,
        "period_start_utc": first_shape.period_start_utc,
        "period_end_utc": first_shape.period_end_utc,
        "extracted_utc": first_shape.extracted_utc,
        "engine_version": first_shape.engine_version,
        "total_analyses": first_shape.denominator_analyses,
        "base_symmetry_analyses": first_sym.base_analyses_with_stored_symmetry_count,
        "files": [FACE_SHAPE_CSV, SYMMETRY_BANDS_CSV],
        "methodology_note": METHODOLOGY_NOTE,
    }


def get_shape_stat(shape: str) -> FaceShapeStat:
    """Return the bundled aggregate row for a specific face shape."""
    slug = normalize_shape(shape)
    for row in _FACE_SHAPE_STATS:
        if row.shape_slug == slug:
            return row
    raise ValueError(f"No bundled statistic row for shape {shape!r}")


def lookup_symmetry_band(score: float) -> Dict[str, Any]:
    """Map a 0-100 geometric symmetry score to its empirical reference band and percentiles."""
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        raise ValueError(f"score must be a finite number between 0 and 100, got {score!r}")
    val = float(score)
    if not math.isfinite(val) or val < 0.0 or val > 100.0:
        raise ValueError(f"score must be between 0 and 100 inclusive, got {score!r}")

    matched: Optional[SymmetryBandStat] = None
    prev_cumulative = 0
    for band in _SYMMETRY_BANDS:
        if band.symmetry_score_band == "95 to 100":
            if val >= 95.0:
                matched = band
                break
        elif band.min_score <= val < band.max_score:
            matched = band
            break
        prev_cumulative = band.cumulative_analyses

    if matched is None:
        raise ValueError(f"Could not match symmetry band for score {score!r}")

    base = matched.base_analyses_with_stored_symmetry_count
    below_pct = round(prev_cumulative / base * 100.0, 2)
    through_pct = matched.cumulative_share_percent
    above_pct = round(max(0.0, 100.0 - through_pct), 2)

    return {
        "score": val,
        "band": matched.symmetry_score_band,
        "band_analyses": matched.analyses,
        "band_share_percent": matched.share_percent,
        "below_band_percent": below_pct,
        "at_or_below_band_percent": through_pct,
        "above_band_percent": above_pct,
        "base_symmetry_analyses": base,
        "source_url": DATASET_SOURCE_URL,
        "doi": DATASET_DOI,
        "methodology_note": METHODOLOGY_NOTE,
    }


def dataset_summary() -> Dict[str, Any]:
    """Return a full JSON-serializable summary of metadata, shapes, and symmetry bands."""
    return {
        "metadata": dataset_metadata(),
        "face_shapes": [row.to_dict() for row in _FACE_SHAPE_STATS],
        "symmetry_bands": [row.to_dict() for row in _SYMMETRY_BANDS],
    }
