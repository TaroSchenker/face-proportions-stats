"""Zero-dependency facial proportion geometry, style guides, and reference dataset library."""

from .client import API_BASE, ApiError, fetch_face_shape_stats, fetch_face_shape_styles
from .dataset import (
    DATASET_DOI,
    DATASET_LICENSE,
    DATASET_SOURCE_URL,
    FaceShapeStat,
    SymmetryBandStat,
    dataset_metadata,
    dataset_summary,
    get_shape_stat,
    load_face_shape_stats,
    load_symmetry_bands,
    lookup_symmetry_band,
)
from .ratios import bilateral_symmetry_index, compute_proportions, facial_thirds
from .styles import (
    CATEGORIES,
    SHAPES,
    all_outcomes,
    classify_answers,
    get_style_guide,
    list_shapes,
    normalize_category,
    normalize_shape,
    questions,
)

__all__ = [
    "API_BASE",
    "ApiError",
    "CATEGORIES",
    "DATASET_DOI",
    "DATASET_LICENSE",
    "DATASET_SOURCE_URL",
    "FaceShapeStat",
    "SHAPES",
    "SymmetryBandStat",
    "all_outcomes",
    "bilateral_symmetry_index",
    "classify_answers",
    "compute_proportions",
    "dataset_metadata",
    "dataset_summary",
    "facial_thirds",
    "fetch_face_shape_stats",
    "fetch_face_shape_styles",
    "get_shape_stat",
    "get_style_guide",
    "list_shapes",
    "load_face_shape_stats",
    "load_symmetry_bands",
    "lookup_symmetry_band",
    "normalize_category",
    "normalize_shape",
    "questions",
]
__version__ = "1.0.0"
