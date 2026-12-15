# face-proportions-stats

A pure-Python library and CLI for deterministic facial proportion geometry, the 4-question 81-path face-shape style guide engine, and the bundled CC-BY 4.0 aggregate reference dataset from [The Face Report](https://thefacereport.com/), with optional **Apache Arrow / Parquet / Feather** columnar I/O and vectorized `pyarrow.compute` ratio kernels.

Full documentation: **[docs.thefacereport.com](https://docs.thefacereport.com/)**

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
- **Apache Arrow, Parquet & Feather Support (`face_proportions_stats.arrow_io`, optional `[arrow]` extra):**
  - Bundles verified **Apache Parquet (`.parquet`)** and **Apache Arrow IPC / Feather v2 (`.feather`)** distributions for all four tables (`face_shape_stats`, `face_shape_monthly`, `symmetry_bands`, `classification_paths`) with explicit `pyarrow.Schema` definitions (`date32`, `int64`, `float64`, `list<string>`) and embedded CC-BY 4.0 / DOI schema metadata.
  - `to_arrow_table()`, `load_bundled_parquet()`, `load_bundled_feather()`, `write_parquet()`, `read_parquet()`, `write_feather()`, `read_feather()`, `write_arrow_stream()`, `read_arrow_stream()`, and `export_all_datasets()`.
  - `compute_proportions_arrow(table)` runs vectorized facial-proportion ratio math and 81-path shape estimation directly in `pyarrow.compute` (accepts `pyarrow.Table`, `pyarrow.RecordBatch`, or any Arrow PyCapsule `__arrow_c_stream__` producer such as DuckDB or Polars).
- **Optional Live REST API Client (`face_proportions_stats.client`):**
  - Stdlib `urllib.request` client for `https://thefacereport.com/api/v1/face-shape-styles` and `/api/v1/face-shape-stats` with strict shape/category allowlist validation and a 5-second default timeout.
- **Zero Core Dependencies:** Core library runs on Python `>=3.9` standard library only; `pyarrow>=12.0` is an optional extra (`[arrow]`).

## Installation

```bash
# Zero-dependency core install
pip install git+https://github.com/TaroSchenker/face-proportions-stats.git@v1.1.0

# With Apache Arrow / Parquet / Feather support (pyarrow)
pip install "face-proportions-stats[arrow] @ git+https://github.com/TaroSchenker/face-proportions-stats.git@v1.1.0"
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

# Export all bundled datasets to Apache Parquet and Arrow IPC (Feather) + SHA256SUMS.txt
face-proportions export-arrow --output-dir ./arrow-export --format both --compression zstd
```

## Python & Apache Arrow Quick Start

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

# 2. Load bundled Apache Parquet & Arrow IPC (Feather v2) tables (requires [arrow])
shapes_tbl = fps.load_bundled_parquet("face_shape_stats")
monthly_tbl = fps.load_bundled_feather("face_shape_monthly")
symmetry_tbl = fps.to_arrow_table("symmetry_bands")
print(shapes_tbl.schema)

# 3. Vectorized batch proportion calculation via pyarrow.compute
import pyarrow as pa

batch = pa.table({
    "face_length": [19.0, 16.5, 21.8],
    "cheekbone_width": [14.0, 14.5, 13.8],
    "forehead_width": [13.0, 13.6, 13.2],
    "jaw_width": [11.8, 13.2, 11.4],
    "jaw_corner": ["in_between", "angular", "rounded"],
})
enriched = fps.compute_proportions_arrow(batch)
print(enriched.select(["length_to_width", "proportion_code", "estimated_shape"]))

# 4. Write custom Parquet / Feather exports
fps.write_parquet("face_shapes.parquet", dataset="face_shape_stats")
fps.write_feather("symmetry_bands.feather", dataset="symmetry_bands")
```

## Companion Visualization Package

For publication-ready Matplotlib charts of these ratios and datasets (proportion radar plots, face-shape distribution charts, symmetry percentile bands, and vertical-third balance plots), see **[mpl-face-proportions](https://github.com/TaroSchenker/mpl-face-proportions)** ([documentation](https://docs.thefacereport.com/mpl-face-proportions/)).

## Scope & Methodological Note

- All ratio, vertical-third, and bilateral-symmetry functions are **purely geometric measurements** intended for styling guides, visualization, and reproducible data analysis. They are **not** clinical, medical, diagnostic, or attractiveness evaluations.
- Bundled statistics summarize **analyses** run on The Face Report from `2026-08-01` to `2026-10-31`, not distinct individuals or a demographic population sample: someone who ran the tool twice is counted twice.

## Links & Licensing

- Documentation: https://docs.thefacereport.com/
- Website: https://thefacereport.com/
- Public API & Developer Docs: https://thefacereport.com/developers
- Face Shape Statistics & Methodology: https://thefacereport.com/guides/face-shape-statistics
- Interactive Face Shape Tool: https://thefacereport.com/tools/face-shape
- Zenodo Dataset Archive: https://doi.org/10.5281/zenodo.24868025
- Code License: MIT (`LICENSE`)
- Bundled CSV, Parquet & Feather Reference Datasets: CC-BY 4.0 (`NOTICE`)
