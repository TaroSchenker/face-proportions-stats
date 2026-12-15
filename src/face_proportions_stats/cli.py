"""Command-line interface for face-proportions-stats."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, List, Optional, Tuple

from . import __version__
from .arrow_io import DATASET_NAMES, export_all_datasets
from .client import ApiError, fetch_face_shape_stats, fetch_face_shape_styles
from .dataset import (
    dataset_metadata,
    dataset_summary,
    get_shape_stat,
    load_face_shape_stats,
    lookup_symmetry_band,
)
from .ratios import bilateral_symmetry_index, compute_proportions, facial_thirds
from .styles import CATEGORIES, SHAPES, classify_answers, get_style_guide, questions


def _dump_json(payload: Any) -> None:
    print(json.dumps(payload, indent=2, ensure_ascii=False))


def _parse_pair(spec: str) -> Tuple[float, float]:
    parts = spec.split(":")
    if len(parts) != 2:
        raise ValueError(f"Invalid pair {spec!r}; expected LEFT:RIGHT (e.g. 4.1:4.0)")
    try:
        return (float(parts[0]), float(parts[1]))
    except ValueError as exc:
        raise ValueError(f"Non-numeric values in pair {spec!r}") from exc


def _print_ratios(res: dict) -> None:
    r = res["ratios"]
    print(f"Estimated geometric shape: {res['estimated_shape'].title()} (code {res['proportion_code']})")
    if len(res["candidate_shapes"]) > 1:
        print(f"Candidate shapes:          {', '.join(s.title() for s in res['candidate_shapes'])}")
    print(f"Length / cheekbone width:  {r['length_to_width']:.4f}")
    print(f"Forehead / cheekbone:      {r['forehead_to_cheekbone']:.4f}")
    print(f"Jaw / cheekbone:           {r['jaw_to_cheekbone']:.4f}")
    print(f"Forehead / jaw:            {r['forehead_to_jaw']:.4f}")
    print(f"Note: {res['note']}")


def _print_styles(guide: dict) -> None:
    print(f"{guide['label']} Face Shape")
    print(f"  {guide['description']}")
    if "eyewear" in guide:
        ew = guide["eyewear"]
        print(f"\nEyewear — best: {', '.join(ew['best'])}")
        print(f"  Avoid: {', '.join(ew['avoid'])}")
        print(f"  Why:   {ew['why']}")
    if "hairstyles" in guide:
        hs = guide["hairstyles"]
        print(f"\nHairstyles — {hs['principle']}")
        women = [item["name"] for item in hs.get("women", [])[:4]]
        men = [item["name"] for item in hs.get("men", [])[:4]]
        if women:
            print(f"  Women: {', '.join(women)}")
        if men:
            print(f"  Men:   {', '.join(men)}")
    if "beards" in guide:
        bd = guide["beards"]
        print(f"\nBeards — {bd['goal']}")
        best = [item["name"] for item in bd.get("best", [])]
        if best:
            print(f"  Best:  {', '.join(best)}")
        print(f"  Avoid: {bd['avoid']}")
    url = guide.get("guide_url") or guide.get("guide")
    if url:
        print(f"\nGuide: {url}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="face-proportions",
        description=(
            "Deterministic facial proportion geometry, 81-path face-shape style guides, "
            "and The Face Report 2.05M-analysis CC-BY 4.0 reference dataset "
            "(https://thefacereport.com/)."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"face-proportions-stats {__version__}",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ratios = sub.add_parser(
        "ratios",
        help="Compute facial proportion ratios and a deterministic geometric shape estimate.",
    )
    p_ratios.add_argument("--length", type=float, required=True, help="Face length (> 0)")
    p_ratios.add_argument("--cheekbone", type=float, required=True, help="Cheekbone width (> 0)")
    p_ratios.add_argument("--forehead", type=float, required=True, help="Forehead width (> 0)")
    p_ratios.add_argument("--jaw", type=float, required=True, help="Jaw width (> 0)")
    p_ratios.add_argument(
        "--jaw-corner",
        choices=["rounded", "in_between", "angular"],
        default=None,
        help="Optional jawline corner qualifier",
    )
    p_ratios.add_argument("--json", action="store_true", dest="as_json", help="Output JSON")

    p_thirds = sub.add_parser(
        "thirds",
        help="Normalize upper, middle, and lower facial thirds against 1/3 balance.",
    )
    p_thirds.add_argument("--upper", type=float, required=True, help="Upper third measurement (> 0)")
    p_thirds.add_argument("--middle", type=float, required=True, help="Middle third measurement (> 0)")
    p_thirds.add_argument("--lower", type=float, required=True, help="Lower third measurement (> 0)")
    p_thirds.add_argument("--json", action="store_true", dest="as_json", help="Output JSON")

    p_sym = sub.add_parser(
        "symmetry",
        help="Compute geometric bilateral symmetry ratio from LEFT:RIGHT distance pairs.",
    )
    p_sym.add_argument(
        "pairs",
        nargs="+",
        help="One or more LEFT:RIGHT positive numeric pairs (e.g. 4.1:4.0 6.5:6.4)",
    )
    p_sym.add_argument("--json", action="store_true", dest="as_json", help="Output JSON")

    p_classify = sub.add_parser(
        "classify",
        help="Run the 4-question, 81-path face-shape classifier.",
    )
    p_classify.add_argument(
        "--list-questions",
        action="store_true",
        help="Print the 4 questions and their 0/1/2 options, then exit",
    )
    p_classify.add_argument("--face-length", type=int, choices=[0, 1, 2], help="Q1 answer (0, 1, 2)")
    p_classify.add_argument("--forehead", type=int, choices=[0, 1, 2], help="Q2 answer (0, 1, 2)")
    p_classify.add_argument("--jaw-width", type=int, choices=[0, 1, 2], help="Q3 answer (0, 1, 2)")
    p_classify.add_argument("--jawline", type=int, choices=[0, 1, 2], help="Q4 answer (0, 1, 2)")
    p_classify.add_argument("--json", action="store_true", dest="as_json", help="Output JSON")

    p_styles = sub.add_parser(
        "styles",
        help="Look up eyewear, hairstyle, and beard guides for a face shape.",
    )
    p_styles.add_argument("shape", choices=list(SHAPES), help="Face shape slug")
    p_styles.add_argument(
        "--category",
        choices=list(CATEGORIES),
        default="all",
        help="Filter to eyewear, hairstyles, beards, or all (default: all)",
    )
    p_styles.add_argument(
        "--live",
        action="store_true",
        help="Fetch from https://thefacereport.com/api/v1/face-shape-styles",
    )
    p_styles.add_argument("--json", action="store_true", dest="as_json", help="Output JSON")

    p_stats = sub.add_parser(
        "stats",
        help="Display 2,048,842-analysis face-shape distribution statistics.",
    )
    p_stats.add_argument("--shape", choices=list(SHAPES), default=None, help="Filter to one shape")
    p_stats.add_argument(
        "--live",
        action="store_true",
        help="Fetch from https://thefacereport.com/api/v1/face-shape-stats",
    )
    p_stats.add_argument("--json", action="store_true", dest="as_json", help="Output JSON")

    p_dataset = sub.add_parser(
        "dataset",
        help="Inspect bundled CC-BY 4.0 dataset metadata, tables, and symmetry-band percentiles.",
    )
    p_dataset.add_argument(
        "--symmetry-score",
        type=float,
        default=None,
        help="Look up empirical symmetry band & cumulative percentiles for a 0-100 score",
    )
    p_dataset.add_argument("--json", action="store_true", dest="as_json", help="Output JSON")

    p_arrow = sub.add_parser(
        "export-arrow",
        help="Export bundled datasets as Apache Parquet and/or Arrow IPC (Feather) files (requires pyarrow).",
    )
    p_arrow.add_argument(
        "--output-dir",
        required=True,
        help="Destination directory for .parquet/.feather files and SHA256SUMS.txt",
    )
    p_arrow.add_argument(
        "--dataset",
        choices=["all", *DATASET_NAMES],
        default="all",
        help="Dataset table to export (default: all)",
    )
    p_arrow.add_argument(
        "--format",
        choices=["parquet", "feather", "both"],
        default="both",
        help="Output format(s) (default: both)",
    )
    p_arrow.add_argument(
        "--compression",
        choices=["zstd", "lz4", "uncompressed"],
        default="zstd",
        help="Compression codec (default: zstd)",
    )
    p_arrow.add_argument("--json", action="store_true", dest="as_json", help="Output JSON manifest")

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "ratios":
            res = compute_proportions(
                face_length=args.length,
                cheekbone_width=args.cheekbone,
                forehead_width=args.forehead,
                jaw_width=args.jaw,
                jaw_corner=args.jaw_corner,
            )
            if args.as_json:
                _dump_json(res)
            else:
                _print_ratios(res)
            return 0

        if args.command == "thirds":
            res = facial_thirds(args.upper, args.middle, args.lower)
            if args.as_json:
                _dump_json(res)
            else:
                pct = res["percentages"]
                print(
                    f"Vertical thirds: upper {pct['upper']:.2f}% | "
                    f"middle {pct['middle']:.2f}% | lower {pct['lower']:.2f}%"
                )
                print(
                    f"Max deviation from 33.33%: {res['max_deviation_pct']:.2f}% "
                    f"({res['dominant_third']})"
                )
            return 0

        if args.command == "symmetry":
            parsed_pairs = [_parse_pair(p) for p in args.pairs]
            res = bilateral_symmetry_index(parsed_pairs)
            if args.as_json:
                _dump_json(res)
            else:
                print(
                    f"Geometric bilateral symmetry: {res['symmetry_percent']:.2f}% "
                    f"(index {res['symmetry_index']:.4f} across {res['pair_count']} pairs)"
                )
                print(f"Mean percent difference:      {res['mean_percent_difference']:.2f}%")
                print(f"Note: {res['note']}")
            return 0

        if args.command == "classify":
            if args.list_questions:
                qs = questions()
                if args.as_json:
                    _dump_json(qs)
                else:
                    for q in qs:
                        print(f"[{q['key']}] {q['title']}")
                        for idx, opt in enumerate(q["options"]):
                            print(f"  {idx}: {opt}")
                return 0

            missing = [
                flag
                for flag, val in (
                    ("--face-length", args.face_length),
                    ("--forehead", args.forehead),
                    ("--jaw-width", args.jaw_width),
                    ("--jawline", args.jawline),
                )
                if val is None
            ]
            if missing:
                parser.error(
                    f"classify requires {', '.join(missing)} (or pass --list-questions)"
                )

            res = classify_answers(
                face_length=args.face_length,
                forehead=args.forehead,
                jaw_width=args.jaw_width,
                jawline=args.jawline,
            )
            if args.as_json:
                _dump_json(res)
            else:
                print(f"Path {res['code']} -> {', '.join(s.title() for s in res['shapes'])}")
                print()
                _print_styles(res["primary_guide"])
            return 0

        if args.command == "styles":
            guide = (
                fetch_face_shape_styles(args.shape, args.category)
                if args.live
                else get_style_guide(args.shape, args.category)
            )
            if args.as_json:
                _dump_json(guide)
            else:
                _print_styles(guide)
            return 0

        if args.command == "stats":
            if args.live:
                live = fetch_face_shape_stats()
                if args.shape:
                    live["shapes"] = [
                        s for s in live.get("shapes", []) if s.get("shape") == args.shape
                    ]
                if args.as_json:
                    _dump_json(live)
                else:
                    print(
                        f"The Face Report live stats ({live['totalAnalyses']:,} analyses, "
                        f"{live['range']}):"
                    )
                    for row in live["shapes"]:
                        print(f"  {row['label']:8} {row['percent']:5.1f}%  ({row['analyses']:,})")
                    print(f"Source: {live['source']}")
                return 0

            meta = dataset_metadata()
            if args.shape:
                row_obj = get_shape_stat(args.shape)
                payload = {"metadata": meta, "shape": row_obj.to_dict()}
                if args.as_json:
                    _dump_json(payload)
                else:
                    print(
                        f"{row_obj.face_shape}: {row_obj.share_percent:.1f}% "
                        f"({row_obj.analyses:,} / {row_obj.denominator_analyses:,} analyses)"
                    )
                    print(
                        f"Monthly: Aug {row_obj.analyses_august:,}, "
                        f"Sep {row_obj.analyses_september:,}, Oct {row_obj.analyses_october:,}"
                    )
                    print(f"Source: {meta['source_url']} (DOI {meta['doi']})")
                return 0

            rows = load_face_shape_stats()
            if args.as_json:
                _dump_json({"metadata": meta, "shapes": [r.to_dict() for r in rows]})
            else:
                print(
                    f"The Face Report Reference Dataset ({meta['total_analyses']:,} analyses, "
                    f"{meta['period_start_utc']} to {meta['period_end_utc']}):"
                )
                for row_obj in rows:
                    print(
                        f"  {row_obj.face_shape:8} {row_obj.share_percent:5.1f}%  "
                        f"({row_obj.analyses:,})"
                    )
                print(f"License: {meta['license']} | DOI: {meta['doi']}")
                print(f"Source:  {meta['source_url']}")
            return 0

        if args.command == "dataset":
            if args.symmetry_score is not None:
                band_info = lookup_symmetry_band(args.symmetry_score)
                if args.as_json:
                    _dump_json(band_info)
                else:
                    print(f"Score {band_info['score']:.1f} -> Band '{band_info['band']}'")
                    print(
                        f"  Band share:  {band_info['band_share_percent']:.1f}% "
                        f"({band_info['band_analyses']:,} / {band_info['base_symmetry_analyses']:,})"
                    )
                    print(
                        f"  Cumulative:  {band_info['below_band_percent']:.2f}% below band | "
                        f"{band_info['at_or_below_band_percent']:.2f}% at or below band | "
                        f"{band_info['above_band_percent']:.2f}% above band"
                    )
                    print(f"  Source:      {band_info['source_url']} (DOI {band_info['doi']})")
                return 0

            summary = dataset_summary()
            if args.as_json:
                _dump_json(summary)
            else:
                meta = summary["metadata"]
                print(meta["title"])
                print(f"  Period:   {meta['period_start_utc']} to {meta['period_end_utc']}")
                print(f"  Analyses: {meta['total_analyses']:,} shape | {meta['base_symmetry_analyses']:,} symmetry")
                print(f"  License:  {meta['license']} | DOI: {meta['doi']}")
                print(f"  Source:   {meta['source_url']}")
                print("\nSymmetry Score Bands:")
                for b in summary["symmetry_bands"]:
                    print(
                        f"  {b['symmetry_score_band']:10} {b['share_percent']:5.1f}%  "
                        f"(cum {b['cumulative_share_percent']:6.2f}%, n={b['analyses']:,})"
                    )
            return 0

        if args.command == "export-arrow":
            selected = None if args.dataset == "all" else [args.dataset]
            fmts = ("parquet", "feather") if args.format == "both" else (args.format,)
            manifest = export_all_datasets(
                args.output_dir,
                datasets=selected,
                formats=fmts,
                compression=args.compression,
            )
            if args.as_json:
                _dump_json(manifest)
            else:
                for ds_name, info in manifest.items():
                    print(f"{ds_name} ({info['rows']} rows):")
                    for fmt, meta_f in info["files"].items():
                        print(f"  [{fmt}] {meta_f['filename']} ({meta_f['bytes']} bytes)")
            return 0

    except (ValueError, ApiError, ImportError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
