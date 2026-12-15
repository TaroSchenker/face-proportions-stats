"""Optional zero-dependency live REST API client for thefacereport.com/api/v1."""

from __future__ import annotations

import json
import math
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, Optional

from .styles import normalize_category, normalize_shape

API_BASE = "https://thefacereport.com/api/v1"
DEFAULT_TIMEOUT = 5.0
MAX_TIMEOUT = 60.0
MAX_RESPONSE_BYTES = 1_048_576  # 1 MiB safety cap
USER_AGENT = "face-proportions-stats/1.0.0 (+https://thefacereport.com/developers)"


class ApiError(RuntimeError):
    """Raised when a live request to The Face Report REST API fails."""

    def __init__(self, message: str, status_code: Optional[int] = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def _validate_timeout(timeout: float) -> float:
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        raise ValueError(f"timeout must be a finite positive number, got {timeout!r}")
    val = float(timeout)
    if not math.isfinite(val) or val <= 0.0 or val > MAX_TIMEOUT:
        raise ValueError(f"timeout must be in (0, {MAX_TIMEOUT}], got {timeout!r}")
    return val


def _get_json(url: str, timeout: float = DEFAULT_TIMEOUT) -> Dict[str, Any]:
    checked_timeout = _validate_timeout(timeout)
    req = urllib.request.Request(
        url,
        headers={"Accept": "application/json", "User-Agent": USER_AGENT},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=checked_timeout) as resp:
            raw = resp.read(MAX_RESPONSE_BYTES + 1)
            if len(raw) > MAX_RESPONSE_BYTES:
                raise ApiError("API response exceeded maximum allowed payload size")
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise ApiError("Unexpected non-object JSON payload from API")
            return data
    except urllib.error.HTTPError as exc:
        raise ApiError(f"HTTP {exc.code} error fetching {url}", status_code=exc.code) from exc
    except urllib.error.URLError as exc:
        raise ApiError(f"Network error fetching {url}: {exc.reason}") from exc
    except TimeoutError as exc:
        raise ApiError(f"Request timed out after {checked_timeout}s fetching {url}") from exc
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ApiError(f"Invalid JSON response from {url}: {exc}") from exc


def fetch_face_shape_styles(
    shape: str,
    category: str = "all",
    *,
    timeout: float = DEFAULT_TIMEOUT,
) -> Dict[str, Any]:
    """Fetch live style guidance from https://thefacereport.com/api/v1/face-shape-styles.

    Both ``shape`` and ``category`` are strictly validated against local allowlists
    before any HTTP request is made.
    """
    valid_shape = normalize_shape(shape)
    valid_category = normalize_category(category)
    qs = urllib.parse.urlencode({"shape": valid_shape, "category": valid_category})
    return _get_json(f"{API_BASE}/face-shape-styles?{qs}", timeout=timeout)


def fetch_face_shape_stats(*, timeout: float = DEFAULT_TIMEOUT) -> Dict[str, Any]:
    """Fetch live aggregate face-shape statistics from https://thefacereport.com/api/v1/face-shape-stats."""
    return _get_json(f"{API_BASE}/face-shape-stats", timeout=timeout)
