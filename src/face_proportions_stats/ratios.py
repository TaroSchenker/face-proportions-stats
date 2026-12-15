"""Deterministic geometric facial proportion, vertical-third, and bilateral symmetry math.

All functions in this module compute purely geometric ratios from caller-supplied
numeric measurements. They are strictly non-clinical and do not make medical,
diagnostic, or attractiveness assessments.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .styles import classify_answers

JAW_CORNER_TO_INDEX: Dict[str, int] = {
    "rounded": 0,
    "in_between": 1,
    "angular": 2,
}


def _validate_positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite positive number, got {value!r}")
    num = float(value)
    if not math.isfinite(num) or num <= 0.0:
        raise ValueError(f"{name} must be a finite positive number (> 0), got {value!r}")
    return num


def _bucket_length_to_width(ratio: float) -> int:
    if ratio < 1.20:
        return 0  # About as long as it is wide
    if ratio < 1.50:
        return 1  # A little longer than wide
    return 2  # Clearly longer than wide


def _bucket_forehead_to_cheekbone(ratio: float) -> int:
    if ratio < 0.88:
        return 0  # Narrower than the cheekbones
    if ratio < 0.98:
        return 1  # Slightly narrower, close to the same
    return 2  # As wide as the cheekbones, or wider


def _bucket_jaw_to_cheekbone(ratio: float) -> int:
    if ratio >= 0.90:
        return 0  # Nearly as wide as the cheekbones
    if ratio >= 0.78:
        return 1  # Somewhat narrower
    return 2  # Much narrower, tapering to the chin


def compute_proportions(
    face_length: float,
    cheekbone_width: float,
    forehead_width: float,
    jaw_width: float,
    *,
    jaw_corner: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute geometric facial width/length ratios and a deterministic shape estimate.

    Measurements may be in any consistent positive unit (cm, mm, inches, or pixels).
    Optionally pass ``jaw_corner`` as ``"rounded"``, ``"in_between"`` (default),
    or ``"angular"`` to refine round-vs-square boundaries.
    """
    length = _validate_positive("face_length", face_length)
    cheekbone = _validate_positive("cheekbone_width", cheekbone_width)
    forehead = _validate_positive("forehead_width", forehead_width)
    jaw = _validate_positive("jaw_width", jaw_width)

    if jaw_corner is None:
        corner_key = "in_between"
    else:
        if not isinstance(jaw_corner, str):
            raise ValueError(
                "jaw_corner must be one of 'rounded', 'in_between', 'angular', or None"
            )
        corner_key = jaw_corner.strip().lower().replace("-", "_").replace(" ", "_")
        if corner_key not in JAW_CORNER_TO_INDEX:
            raise ValueError(
                f"Invalid jaw_corner {jaw_corner!r}; expected 'rounded', 'in_between', or 'angular'"
            )

    length_to_width = length / cheekbone
    forehead_to_cheekbone = forehead / cheekbone
    jaw_to_cheekbone = jaw / cheekbone
    forehead_to_jaw = forehead / jaw

    classification = classify_answers(
        face_length=_bucket_length_to_width(length_to_width),
        forehead=_bucket_forehead_to_cheekbone(forehead_to_cheekbone),
        jaw_width=_bucket_jaw_to_cheekbone(jaw_to_cheekbone),
        jawline=JAW_CORNER_TO_INDEX[corner_key],
    )

    return {
        "measurements": {
            "face_length": length,
            "cheekbone_width": cheekbone,
            "forehead_width": forehead,
            "jaw_width": jaw,
        },
        "ratios": {
            "length_to_width": round(length_to_width, 4),
            "forehead_to_cheekbone": round(forehead_to_cheekbone, 4),
            "jaw_to_cheekbone": round(jaw_to_cheekbone, 4),
            "forehead_to_jaw": round(forehead_to_jaw, 4),
        },
        "jaw_corner": corner_key,
        "proportion_code": classification["code"],
        "estimated_shape": classification["primary_shape"],
        "candidate_shapes": classification["shapes"],
        "note": (
            "Deterministic geometric proportion estimate only; "
            "not a clinical, medical, or attractiveness assessment."
        ),
    }


def facial_thirds(
    upper_third: float,
    middle_third: float,
    lower_third: float,
) -> Dict[str, Any]:
    """Normalize vertical facial thirds to percentages and compute deviation from 1/3 balance."""
    upper = _validate_positive("upper_third", upper_third)
    middle = _validate_positive("middle_third", middle_third)
    lower = _validate_positive("lower_third", lower_third)

    total = upper + middle + lower
    ideal = 100.0 / 3.0

    upper_frac = upper / total
    middle_frac = middle / total
    lower_frac = lower / total

    upper_pct = upper_frac * 100.0
    middle_pct = middle_frac * 100.0
    lower_pct = lower_frac * 100.0

    deviations = {
        "upper": upper_pct - ideal,
        "middle": middle_pct - ideal,
        "lower": lower_pct - ideal,
    }
    max_dev = max(abs(v) for v in deviations.values())

    if max_dev <= 2.0:
        dominant = "balanced"
    else:
        dominant = max(
            (("upper", upper_pct), ("middle", middle_pct), ("lower", lower_pct)),
            key=lambda item: item[1],
        )[0]

    return {
        "total": round(total, 4),
        "fractions": {
            "upper": round(upper_frac, 4),
            "middle": round(middle_frac, 4),
            "lower": round(lower_frac, 4),
        },
        "percentages": {
            "upper": round(upper_pct, 2),
            "middle": round(middle_pct, 2),
            "lower": round(lower_pct, 2),
        },
        "deviations_from_one_third_pct": {
            "upper": round(deviations["upper"], 2),
            "middle": round(deviations["middle"], 2),
            "lower": round(deviations["lower"], 2),
        },
        "max_deviation_pct": round(max_dev, 2),
        "dominant_third": dominant,
        "within_five_pct_balance": max_dev <= 5.0,
        "note": "Deterministic geometric vertical-third ratio only; non-clinical measurement.",
    }


def bilateral_symmetry_index(
    left_right_pairs: Sequence[Tuple[float, float]],
) -> Dict[str, Any]:
    """Compute a deterministic geometric bilateral symmetry ratio from paired distances.

    Each pair ``(left, right)`` must contain two finite positive numbers in the same unit
    (for example, landmark distances from a facial midline). For each pair the ratio is
    ``min(left, right) / max(left, right)`` in ``(0, 1]``.

    This is a pure geometric measurement and is strictly non-clinical.
    """
    if isinstance(left_right_pairs, (str, bytes, bytearray, dict)):
        raise ValueError("left_right_pairs must be a non-empty sequence of (left, right) pairs")
    try:
        pairs_list = list(left_right_pairs)
    except TypeError as exc:
        raise ValueError("left_right_pairs must be a sequence of (left, right) pairs") from exc

    if not pairs_list:
        raise ValueError("left_right_pairs must contain at least one (left, right) pair")

    pair_results: List[Dict[str, float]] = []
    ratios: List[float] = []
    pct_diffs: List[float] = []
    asymmetry_ratios: List[float] = []

    for idx, pair in enumerate(pairs_list):
        if isinstance(pair, (str, bytes, bytearray, dict)):
            raise ValueError(f"Pair at index {idx} must be a 2-element (left, right) sequence")
        try:
            items = list(pair)
        except TypeError as exc:
            raise ValueError(f"Pair at index {idx} must be a 2-element (left, right) sequence") from exc
        if len(items) != 2:
            raise ValueError(f"Pair at index {idx} must have exactly 2 values, got {len(items)}")

        left = _validate_positive(f"left_right_pairs[{idx}][0]", items[0])
        right = _validate_positive(f"left_right_pairs[{idx}][1]", items[1])

        hi = max(left, right)
        lo = min(left, right)
        ratio = lo / hi
        asym = (hi - lo) / hi
        mean_val = (left + right) / 2.0
        pct_diff = abs(left - right) / mean_val * 100.0

        ratios.append(ratio)
        pct_diffs.append(pct_diff)
        asymmetry_ratios.append(asym)
        pair_results.append(
            {
                "left": left,
                "right": right,
                "ratio": round(ratio, 4),
                "percent_difference": round(pct_diff, 2),
            }
        )

    mean_ratio = sum(ratios) / len(ratios)
    mean_pct_diff = sum(pct_diffs) / len(pct_diffs)
    max_asym = max(asymmetry_ratios)

    return {
        "pair_count": len(pair_results),
        "symmetry_index": round(mean_ratio, 4),
        "symmetry_percent": round(mean_ratio * 100.0, 2),
        "mean_percent_difference": round(mean_pct_diff, 2),
        "max_pair_asymmetry_ratio": round(max_asym, 4),
        "pairs": pair_results,
        "note": (
            "Deterministic geometric paired left/right distance ratio only. "
            "Non-clinical measurement; not a medical or attractiveness score."
        ),
    }
