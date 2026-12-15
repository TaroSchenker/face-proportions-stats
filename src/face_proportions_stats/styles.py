"""Deterministic 4-question, 81-path face-shape classifier and offline style guides."""

from __future__ import annotations

import copy
import json
from importlib import resources
from typing import Any, Dict, List, Tuple

SHAPES: Tuple[str, ...] = ("oval", "round", "square", "heart", "diamond", "oblong")
CATEGORIES: Tuple[str, ...] = ("all", "eyewear", "hairstyles", "beards")
STYLE_TOOL_URL = "https://thefacereport.com/tools/face-shape"

_SHAPE_SET = frozenset(SHAPES)
_CATEGORY_SET = frozenset(CATEGORIES)


def _load_style_data() -> Dict[str, Any]:
    raw = (
        resources.files("face_proportions_stats.data")
        .joinpath("style-finder-data.json")
        .read_text(encoding="utf-8")
    )
    return json.loads(raw)


_DATA: Dict[str, Any] = _load_style_data()


def normalize_shape(shape: str) -> str:
    """Validate and normalize a face-shape identifier against the 6-shape allowlist."""
    if not isinstance(shape, str):
        raise ValueError(f"shape must be a string; valid shapes: {', '.join(SHAPES)}")
    cleaned = shape.strip().lower()
    if cleaned not in _SHAPE_SET:
        raise ValueError(f"Invalid face shape {shape!r}; valid shapes: {', '.join(SHAPES)}")
    return cleaned


def normalize_category(category: str) -> str:
    """Validate and normalize a style-guide category against the allowlist."""
    if not isinstance(category, str):
        raise ValueError(f"category must be a string; valid categories: {', '.join(CATEGORIES)}")
    cleaned = category.strip().lower()
    if cleaned not in _CATEGORY_SET:
        raise ValueError(
            f"Invalid style category {category!r}; valid categories: {', '.join(CATEGORIES)}"
        )
    return cleaned


def _validate_choice(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value not in (0, 1, 2):
        raise ValueError(f"{name} must be an integer in {{0, 1, 2}}, got {value!r}")
    return value


def questions() -> List[Dict[str, Any]]:
    """Return the 4 ordered proportion questions and their 3 options (0, 1, 2)."""
    return copy.deepcopy(_DATA["questions"])


def list_shapes() -> List[Dict[str, str]]:
    """Return summary metadata for all 6 canonical face shapes."""
    out: List[Dict[str, str]] = []
    for slug in _DATA["shapeOrder"]:
        entry = _DATA["styles"][slug]
        out.append(
            {
                "shape": entry["shape"],
                "label": entry["label"],
                "description": entry["description"],
            }
        )
    return out


def all_outcomes() -> Dict[str, List[str]]:
    """Return a copy of the complete 81-path (0000-2222) classification lookup table."""
    return copy.deepcopy(_DATA["outcomes"])


def get_style_guide(shape: str, category: str = "all") -> Dict[str, Any]:
    """Return offline eyewear, hairstyle, and/or beard style guides for a face shape."""
    shape_slug = normalize_shape(shape)
    cat = normalize_category(category)
    raw = _DATA["styles"][shape_slug]

    result: Dict[str, Any] = {
        "shape": raw["shape"],
        "label": raw["label"],
        "description": raw["description"],
        "guide_url": STYLE_TOOL_URL,
    }
    if cat in ("all", "eyewear"):
        result["eyewear"] = copy.deepcopy(raw["eyewear"])
    if cat in ("all", "hairstyles"):
        result["hairstyles"] = copy.deepcopy(raw["hairstyles"])
    if cat in ("all", "beards"):
        result["beards"] = copy.deepcopy(raw["beards"])
    return result


def classify_answers(
    face_length: int,
    forehead: int,
    jaw_width: int,
    jawline: int,
) -> Dict[str, Any]:
    """Classify a 4-question proportion path (each answer 0, 1, or 2) across all 81 paths."""
    q0 = _validate_choice("face_length", face_length)
    q1 = _validate_choice("forehead", forehead)
    q2 = _validate_choice("jaw_width", jaw_width)
    q3 = _validate_choice("jawline", jawline)

    code = f"{q0}{q1}{q2}{q3}"
    shapes = list(_DATA["outcomes"][code])
    q_list = _DATA["questions"]
    answers = {
        q_list[0]["key"]: {"index": q0, "option": q_list[0]["options"][q0]},
        q_list[1]["key"]: {"index": q1, "option": q_list[1]["options"][q1]},
        q_list[2]["key"]: {"index": q2, "option": q_list[2]["options"][q2]},
        q_list[3]["key"]: {"index": q3, "option": q_list[3]["options"][q3]},
    }
    return {
        "code": code,
        "answers": answers,
        "primary_shape": shapes[0],
        "shapes": shapes,
        "primary_guide": get_style_guide(shapes[0]),
    }
