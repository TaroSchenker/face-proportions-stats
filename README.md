# face-proportions-stats

A zero-dependency pure-Python library and CLI for deterministic facial proportion geometry, the 4-question 81-path face-shape style guide engine, and the bundled CC-BY 4.0 aggregate reference dataset from [The Face Report](https://thefacereport.com/).

## Features

- **Geometric Facial Proportion Calculator (`face_proportions_stats.ratios`):**
  - `compute_proportions(face_length, cheekbone_width, forehead_width, jaw_width)` computes length-to-width, forehead-to-cheekbone, jaw-to-cheekbone, and forehead-to-jaw ratios plus a deterministic geometric face-shape estimate.
  - `facial_thirds(upper_third, middle_third, lower_third)` returns normalized vertical-third percentages and deviation from equal `1/3` balance.
  - `bilateral_symmetry_index(left_right_pairs)` computes deterministic paired left/right distance symmetry ratios (`min(L, R) / max(L, R)`).
- **81-Path Face-Shape & Style Guide Engine (`face_proportions_stats.styles`):**
  - Bundles the complete 4-question, 81-path decision table (`0000`–`2222`) across all six shapes (`oval`, `round`, `square`, `heart`, `diamond`, `oblong`).
  - Offline lookup for eyewear frames, women's and men's hairstyles, beard styles, and avoid lists.
- **Bundled 2,048,842-Analysis CC-BY 4.0 Reference Dataset (`face_proportions_stats.dataset`):**
  - Bundles both official CSVs covering **1 August – 31 October 2026** (`2,048,842` face-shape analyses; `2,015,960` analyses with stored symmetry score counts; Zenodo DOI `10.5281/zenodo.24868025`).
  - Typed `dataclass` loaders, empirical symmetry-band percentile lookups, and full attribution metadata.
- **Optional Live REST API Client (`face_proportions_stats.client`):**
  - Stdlib `urllib.request` client for `https://thefacereport.com/api/v1/face-shape-styles` and `/api/v1/face-shape-stats` with strict shape/category allowlist validation and a 5-second default timeout.
- **Zero Third-Party Dependencies:** Python `>=3.9` standard library only.

## Installation

```bash
pip install git+https://github.com/TaroSchenker/face-proportions-stats.git@v1.0.0
```

## CLI Quick Start

```bash
# Compute facial proportion ratios and geometric shape estimate
face-proportions ratios --length 19.0 --cheekbone 14.0 --forehead 13.0 --jaw 11.8

# Run the 4-question 81-path classifier
face-proportions classify --face-length 1 --forehead 1 --jaw-width 1 --jawline 1

# Look up offline eyewear, hairstyle, and beard guides (or add --live for API data)
face-proportions styles oval --category eyewear

# View bundled 2,048,842-analysis face-shape statistics (or add --live)
face-proportions stats --json

# Inspect full CC-BY 4.0 dataset metadata and symmetry band percentiles
face-proportions dataset --symmetry-score 82
```

## Python Quick Start

```python
import face_proportions_stats as fps

# 1. Deterministic geometric ratios
props = fps.compute_proportions(
    face_length=19.0,
    cheekbone_width=14.0,
    forehead_width=13.0,
    jaw_width=11.8,
)
print(props["estimated_shape"], props["ratios"]["length_to_width"])

# 2. Vertical facial thirds & bilateral distance symmetry
thirds = fps.facial_thirds(6.2, 6.4, 6.4)
sym = fps.bilateral_symmetry_index([(4.1, 4.0), (6.5, 6.4), (5.2, 5.1)])
print(thirds["max_deviation_pct"], sym["symmetry_percent"])

# 3. 4-question 81-path style guide
result = fps.classify_answers(face_length=1, forehead=2, jaw_width=2, jawline=1)
guide = fps.get_style_guide(result["primary_shape"], category="eyewear")
print(result["primary_shape"], guide["eyewear"]["best"])

# 4. Bundled CC-BY 4.0 reference dataset
shapes = fps.load_face_shape_stats()
band = fps.lookup_symmetry_band(82.5)
print(shapes[0].face_shape, shapes[0].share_percent, band["band"])
```

## Scope & Methodological Note

- All ratio, vertical-third, and bilateral-symmetry functions are **purely geometric measurements** intended for styling guides, visualization, and reproducible data analysis. They are **not** clinical, medical, diagnostic, or attractiveness evaluations.
- Bundled statistics summarize **analyses** run on The Face Report from `2026-08-01` to `2026-10-31`, not distinct individuals or a demographic population sample: someone who ran the tool twice is counted twice.

## Links & Licensing

- Website: https://thefacereport.com/
- Public API & Developer Docs: https://thefacereport.com/developers
- Face Shape Statistics & Methodology: https://thefacereport.com/guides/face-shape-statistics
- Interactive Face Shape Tool: https://thefacereport.com/tools/face-shape
- Zenodo Dataset Archive: https://doi.org/10.5281/zenodo.24868025
- Code License: MIT (`LICENSE`)
- Bundled CSV Reference Datasets: CC-BY 4.0 (`NOTICE`)
