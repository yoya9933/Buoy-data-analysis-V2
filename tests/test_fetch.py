import csv
import os
import sys
import tempfile
import types
import unittest
from datetime import datetime, timedelta
from unittest import mock


def _install_fetch_stubs():
    if "schedule" not in sys.modules:
        stub = types.ModuleType("schedule")
        stub.every = lambda *a, **k: types.SimpleNamespace(days=None)
        sys.modules["schedule"] = stub
    if "dotenv" not in sys.modules:
        stub = types.ModuleType("dotenv")
        stub.load_dotenv = lambda *a, **k: False
        sys.modules["dotenv"] = stub
    if "requests" not in sys.modules:
        stub = types.ModuleType("requests")

        class RequestException(Exception):
            pass

        class HTTPError(RequestException):
            def __init__(self, message="", response=None):
                super().__init__(message)
                self.response = response

        stub.RequestException = RequestException
        stub.HTTPError = HTTPError
        stub.get = lambda *a, **k: None
        sys.modules["requests"] = stub


_install_fetch_stubs()
import requests  # noqa: E402
import fetch  # noqa: E402


class FakeResponse:
    def __init__(self, status_code, payload=None, text=""):
        self.status_code = status_code
        self._payload = payload
        self.text = text

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} error", response=self)


class IterTimeWindowsTests(unittest.TestCase):
    def test_windows_cover_range_without_gaps_or_overlap(self):
        start = datetime(2024, 1, 1, 0, 0)
        end = start + timedelta(hours=50)
        windows = list(fetch.iter_time_windows(start, end, max_hours=24))
        self.assertEqual(windows[0][0], start)
        self.assertEqual(windows[-1][1], end)
        self.assertTrue(all(b <= c for (_, b), (c, _) in zip(windows, windows[1:])))
        self.assertTrue(all((b - a) <= timedelta(hours=24) for a, b in windows))

    def test_non_positive_or_none_max_hours_raises(self):
        start = datetime(2024, 1, 1)
        with self.assertRaises(ValueError):
            list(fetch.iter_time_windows(start, start + timedelta(hours=1), 0))
        with self.assertRaises(ValueError):
            list(fetch.iter_time_windows(start, start + timedelta(hours=1), None))


class RequestJsonTests(unittest.TestCase):
    def setUp(self):
        self.sleep_patch = mock.patch.object(fetch.time, "sleep")
        self.sleep = self.sleep_patch.start()
        self.addCleanup(self.sleep_patch.stop)
        fetch.MAX_RETRIES = 3

    def test_403_is_not_retried(self):
        response = FakeResponse(403, {"error": {"detail": "forbidden"}})
        with mock.patch.object(fetch.requests, "get", return_value=response) as get:
            with self.assertRaises(RuntimeError):
                fetch.request_json("https://example.test", source="nodass")
        self.assertEqual(get.call_count, 1)
        self.sleep.assert_not_called()

    def test_429_is_retried(self):
        response = FakeResponse(429, {"error": {"detail": "rate limit"}})
        with mock.patch.object(fetch.requests, "get", return_value=response) as get:
            with self.assertRaises(RuntimeError):
                fetch.request_json("https://example.test", source="cwa")
        self.assertEqual(get.call_count, 3)
        self.assertEqual(self.sleep.call_count, 2)

    def test_server_error_then_success(self):
        responses = [FakeResponse(500, text="err"), FakeResponse(503, text="err"), FakeResponse(200, {"ok": True})]
        with mock.patch.object(fetch.requests, "get", side_effect=responses) as get:
            result = fetch.request_json("https://example.test")
        self.assertEqual(result, {"ok": True})
        self.assertEqual(get.call_count, 3)
        self.assertEqual(self.sleep.call_count, 2)

    def test_invalid_json_is_retried(self):
        response = FakeResponse(200, ValueError("bad json"))
        with mock.patch.object(fetch.requests, "get", return_value=response) as get:
            with self.assertRaises(RuntimeError):
                fetch.request_json("https://example.test")
        self.assertEqual(get.call_count, 3)


class ParseCsvTests(unittest.TestCase):
    def test_three_header_csv_and_skip_non_dict_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            old_output = fetch.OUTPUT
            fetch.OUTPUT = os.path.join(tmp, "buoy")
            self.addCleanup(setattr, fetch, "OUTPUT", old_output)
            device_id = "1456"
            rows = [
                {column: column for column in fetch.CSV_COLUMNS},
                "not-a-dict",
            ]
            fetch.parse_to_csv(rows, device_id)
            output = os.path.join(fetch.OUTPUT, device_id, f"{datetime.now().strftime('%Y%m')}.csv")
            with open(output, encoding="utf-8", newline="") as handle:
                all_rows = list(csv.reader(handle))
            self.assertEqual(len(all_rows), 4)
            self.assertEqual(all_rows[0], fetch.CSV_CHINESE_COLUMNS)
            self.assertEqual(all_rows[1], fetch.CSV_COLUMNS)
            self.assertEqual(all_rows[2], fetch.CSV_UNITS)
            self.assertEqual(all_rows[3], fetch.CSV_COLUMNS)

    def test_empty_data_does_not_create_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            old_output = fetch.OUTPUT
            fetch.OUTPUT = tmp
            self.addCleanup(setattr, fetch, "OUTPUT", old_output)
            fetch.parse_to_csv(None, "1456")
            self.assertEqual(os.listdir(tmp), [])

    def test_parse_to_csv_keeps_different_stations_at_same_timestamp(self):
        with tempfile.TemporaryDirectory() as tmp:
            old_output = fetch.OUTPUT
            fetch.OUTPUT = os.path.join(tmp, "buoy")
            self.addCleanup(setattr, fetch, "OUTPUT", old_output)
            device_id = "1456"
            rows = [
                {"StationID": "466920", "time": "2024-01-01T00:00:00+08:00", "Wave_Height_Significant": "1.0"},
                {"StationID": "466940", "time": "2024-01-01T00:00:00+08:00", "Wave_Height_Significant": "2.0"},
                {"StationID": "466920", "time": "2024-01-01T08:00:00+08:00", "Wave_Height_Significant": "1.5"},
            ]
            fetch.parse_to_csv(rows, device_id)
            output = os.path.join(fetch.OUTPUT, device_id, f"{datetime.now().strftime('%Y%m')}.csv")
            with open(output, encoding="utf-8", newline="") as handle:
                data_rows = list(csv.reader(handle))[3:]
            station_index = fetch.CSV_COLUMNS.index("StationID")
            wave_index = fetch.CSV_COLUMNS.index("Wave_Height_Significant")
            self.assertEqual(len(data_rows), 3)
            self.assertEqual(
                {(row[station_index], row[wave_index]) for row in data_rows},
                {("466920", "1.0"), ("466940", "2.0"), ("466920", "1.5")},
            )


if __name__ == "__main__":
    unittest.main()
