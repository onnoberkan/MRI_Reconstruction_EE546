"""Verify interrupted transfers cannot silently produce corrupt training files."""
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import h5py
import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from download import download

UUID = "52c2fd53-d233-4444-8bfd-7c454240d314"


def payload():
    buffer = io.BytesIO()
    with h5py.File(buffer, "w") as handle:
        handle["kspace"] = np.ones((1, 2, 16, 16), dtype=np.complex64)
    return buffer.getvalue()


def response(data, status=200, content_range=None):
    result = MagicMock()
    result.__enter__.return_value = result
    result.status_code = status
    result.headers = {"Content-Length": str(len(data))}
    if content_range:
        result.headers["Content-Range"] = content_range
    result.iter_content.return_value = iter([data[:32], data[32:]])
    return result


class DownloadTests(unittest.TestCase):
    def test_connection_timeout_reports_no_nonexistent_partial_file(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch("download.requests.get", side_effect=requests.ConnectTimeout("test timeout")) as request:
                with self.assertRaisesRegex(SystemExit, "No partial data file was created"):
                    download(UUID, Path(folder))
            self.assertEqual(request.call_args.args[0], f"http://mridata.org/download/{UUID}")
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_html_is_rejected_before_creating_data_file(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch("download.requests.get", return_value=response(b"<html>server error</html>")):
                with self.assertRaisesRegex(ValueError, "not return an HDF5"):
                    download(UUID, Path(folder))
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_range_ignored_restarts_instead_of_appending(self):
        data = payload()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / f"{UUID}.h5.part").write_bytes(data[:64])
            with patch("download.requests.get", return_value=response(data)):
                download(UUID, root)
            self.assertEqual((root / f"{UUID}.h5").read_bytes(), data)
            self.assertTrue((root / f"{UUID}.download.json").exists())

    def test_valid_range_resumes_without_losing_prefix(self):
        data = payload()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / f"{UUID}.h5.part").write_bytes(data[:64])
            reply = response(data[64:], 206, f"bytes 64-{len(data)-1}/{len(data)}")
            with patch("download.requests.get", return_value=reply) as request:
                download(UUID, root)
            self.assertEqual(request.call_args.kwargs["headers"], {"Range": "bytes=64-"})
            self.assertEqual((root / f"{UUID}.h5").read_bytes(), data)


if __name__ == "__main__":
    unittest.main()
