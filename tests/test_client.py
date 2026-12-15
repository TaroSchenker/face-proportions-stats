import io
import json
import unittest
import urllib.error
from unittest import mock

from face_proportions_stats.client import (
    MAX_RESPONSE_BYTES,
    ApiError,
    fetch_face_shape_stats,
    fetch_face_shape_styles,
)


class _FakeResponse:
    def __init__(self, payload: bytes) -> None:
        self._buf = io.BytesIO(payload)

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *args: object) -> None:
        return None


class TestClient(unittest.TestCase):
    @mock.patch("urllib.request.urlopen")
    def test_allowlist_blocks_bad_params_before_network(self, mock_open: mock.MagicMock) -> None:
        with self.assertRaises(ValueError):
            fetch_face_shape_styles("../etc/passwd")
        with self.assertRaises(ValueError):
            fetch_face_shape_styles("oval", "invalid")
        with self.assertRaises(ValueError):
            fetch_face_shape_styles("oval", "eyewear", timeout=0)
        with self.assertRaises(ValueError):
            fetch_face_shape_stats(timeout=999)
        with self.assertRaises(ValueError):
            fetch_face_shape_stats(timeout=True)  # type: ignore[arg-type]
        mock_open.assert_not_called()

    @mock.patch("urllib.request.urlopen")
    def test_fetch_styles_and_stats_happy_path(self, mock_open: mock.MagicMock) -> None:
        mock_open.return_value = _FakeResponse(json.dumps({"shape": "oval"}).encode("utf-8"))
        res = fetch_face_shape_styles("Oval", "Eyewear", timeout=4.0)
        self.assertEqual(res["shape"], "oval")
        req = mock_open.call_args.args[0]
        self.assertEqual(
            req.full_url,
            "https://thefacereport.com/api/v1/face-shape-styles?shape=oval&category=eyewear",
        )
        self.assertEqual(mock_open.call_args.kwargs["timeout"], 4.0)

        mock_open.return_value = _FakeResponse(
            json.dumps({"totalAnalyses": 2048842}).encode("utf-8")
        )
        stats = fetch_face_shape_stats()
        self.assertEqual(stats["totalAnalyses"], 2048842)
        self.assertEqual(mock_open.call_args.kwargs["timeout"], 5.0)

    @mock.patch("urllib.request.urlopen")
    def test_error_handling(self, mock_open: mock.MagicMock) -> None:
        mock_open.side_effect = urllib.error.HTTPError(
            "https://thefacereport.com/api/v1/face-shape-stats", 503, "Unavailable", {}, None
        )
        with self.assertRaises(ApiError) as ctx:
            fetch_face_shape_stats()
        self.assertEqual(ctx.exception.status_code, 503)

        mock_open.side_effect = urllib.error.URLError("dns failure")
        with self.assertRaises(ApiError):
            fetch_face_shape_stats()

        mock_open.side_effect = TimeoutError("timed out")
        with self.assertRaises(ApiError):
            fetch_face_shape_stats()

        mock_open.side_effect = None
        mock_open.return_value = _FakeResponse(b"not-json")
        with self.assertRaises(ApiError):
            fetch_face_shape_stats()

        mock_open.return_value = _FakeResponse(b"x" * (MAX_RESPONSE_BYTES + 10))
        with self.assertRaises(ApiError):
            fetch_face_shape_stats()


if __name__ == "__main__":
    unittest.main()
