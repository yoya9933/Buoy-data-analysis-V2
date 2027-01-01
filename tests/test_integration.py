import csv
import functools
import os
import sys
import tempfile
import types
import unittest

import numpy as np
import pandas as pd


def _install_runtime_stubs():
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
    if "streamlit" not in sys.modules:
        stub = types.ModuleType("streamlit")

        class _Cache:
            def __call__(self, *args, **kwargs):
                if args and callable(args[0]) and len(args) == 1 and not kwargs:
                    return args[0]

                def decorator(func):
                    @functools.wraps(func)
                    def wrapper(*f_args, **f_kwargs):
                        return func(*f_args, **f_kwargs)

                    return wrapper

                return decorator

        class _SessionState(dict):
            def __getattr__(self, name):
                try:
                    return self[name]
                except KeyError as exc:
                    raise AttributeError(name) from exc

            def __setattr__(self, name, value):
                self[name] = value

        stub.cache_data = _Cache()
        stub.cache_resource = _Cache()
        stub.session_state = _SessionState(devices=[])
        stub.expander = lambda *a, **k: None
        stub.info = lambda *a, **k: None
        stub.error = lambda *a, **k: None
        stub.warning = lambda *a, **k: None
        stub.stop = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("st.stop called"))
        sys.modules["streamlit"] = stub


_install_runtime_stubs()
import fetch  # noqa: E402
import utils.helpers as helpers  # noqa: E402
from utils import core  # noqa: E402


def _base_row():
    return {column: "" for column in fetch.CSV_COLUMNS}


class FetchDedupAndEndToEndTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        old_output = fetch.OUTPUT
        fetch.OUTPUT = os.path.join(self.tmp.name, "buoy")
        self.addCleanup(setattr, fetch, "OUTPUT", old_output)
        self.device_id = "1456"

    def _output_path(self):
        station_dir = os.path.join(fetch.OUTPUT, self.device_id)
        files = [name for name in os.listdir(station_dir) if name.endswith(".csv")]
        self.assertEqual(len(files), 1)
        return os.path.join(station_dir, files[0])

    def _read_output(self):
        with open(self._output_path(), encoding="utf-8", newline="") as handle:
            return list(csv.reader(handle))

    def test_parse_to_csv_dedup_merges_by_timestamp_and_keeps_latest(self):
        base = _base_row()
        rows_first = [
            {**base, "StationID": self.device_id, "time": "2024-01-01T02:00:00+08:00", "Wave_Height_Significant": "2.0"},
            {**base, "StationID": self.device_id, "time": "2024-01-01T00:00:00Z", "Wave_Height_Significant": "1.0"},
            {**base, "StationID": self.device_id, "time": "2024-01-01T01:00:00+08:00", "Wave_Height_Significant": "1.5"},
        ]
        fetch.parse_to_csv(rows_first, self.device_id)
        rows_second = [
            # 08:00+08:00 與 00:00Z 為同一時刻，新觀測應覆蓋舊值
            {**base, "StationID": self.device_id, "time": "2024-01-01T08:00:00+08:00", "Wave_Height_Significant": "9.5"},
            {**base, "StationID": self.device_id, "time": "2024-01-01T03:00:00+08:00", "Wave_Height_Significant": "3.0"},
            # 同一批次內重複時刻，保留最後一筆
            {**base, "StationID": self.device_id, "time": "2024-01-01T03:00:00+08:00", "Wave_Height_Significant": "3.5"},
            "not-a-dict",
        ]
        fetch.parse_to_csv(rows_second, self.device_id)

        all_rows = self._read_output()
        self.assertEqual(all_rows[0], fetch.CSV_CHINESE_COLUMNS)
        self.assertEqual(all_rows[1], fetch.CSV_COLUMNS)
        self.assertEqual(all_rows[2], fetch.CSV_UNITS)
        data_rows = all_rows[3:]
        self.assertEqual(len(data_rows), 4)
        time_index = fetch.CSV_COLUMNS.index("time")
        wave_index = fetch.CSV_COLUMNS.index("Wave_Height_Significant")
        self.assertEqual(
            [row[time_index] for row in data_rows],
            [
                "2024-01-01T01:00:00+08:00",
                "2024-01-01T02:00:00+08:00",
                "2024-01-01T03:00:00+08:00",
                "2024-01-01T08:00:00+08:00",
            ],
        )
        self.assertEqual(
            [row[wave_index] for row in data_rows],
            ["1.5", "2.0", "3.5", "9.5"],
        )

    def test_parse_to_csv_ignores_non_dict_batch_and_preserves_existing_file(self):
        fetch.parse_to_csv(["not-a-dict", 123], self.device_id)
        self.assertFalse(os.path.exists(os.path.join(fetch.OUTPUT, self.device_id)))

    def test_three_header_csv_roundtrip_fetch_helpers_core(self):
        base = _base_row()
        rows = [
            {
                **base,
                "StationID": self.device_id,
                "time": "2023-12-31T16:00:00Z",
                "Wave_Height_Significant": "1.5",
                "Wind_Speed": "5.0",
            },
            {
                **base,
                "StationID": self.device_id,
                "time": "2024-01-01T08:00:00+08:00",
                "Wave_Height_Significant": "-99",
                "Wind_Speed": "12.5",
            },
        ]
        fetch.parse_to_csv(rows, self.device_id)
        path = self._output_path()

        with open(path, encoding="utf-8", newline="") as handle:
            raw_rows = list(csv.reader(handle))
        self.assertEqual(len(raw_rows), 5)
        self.assertEqual(raw_rows[0], fetch.CSV_CHINESE_COLUMNS)
        self.assertEqual(raw_rows[1], fetch.CSV_COLUMNS)
        self.assertEqual(raw_rows[2], fetch.CSV_UNITS)

        frame = helpers.load_single_file(path)
        self.assertIsNotNone(frame)
        self.assertFalse(frame.empty)
        self.assertIsNone(frame["time"].dt.tz)
        self.assertEqual(len(frame), 2)
        self.assertEqual(frame["time"].iloc[0], pd.Timestamp("2024-01-01 00:00:00"))
        self.assertEqual(frame["time"].iloc[1], pd.Timestamp("2024-01-01 08:00:00"))
        self.assertAlmostEqual(frame["Wave_Height_Significant"].iloc[0], 1.5)
        self.assertTrue(pd.isna(frame["Wave_Height_Significant"].iloc[1]))
        self.assertAlmostEqual(frame["Wind_Speed"].iloc[1], 12.5)

        cleaned_wave = core.clean_numeric_series(
            frame["Wave_Height_Significant"], param="Wave_Height_Significant"
        )
        self.assertTrue(np.isnan(cleaned_wave.iloc[1]))
        metrics = core.compute_error_metrics(
            frame["Wave_Height_Significant"], cleaned_wave, epsilon=0.1
        )
        self.assertEqual(metrics["count"], 1)
        self.assertEqual(
            core.evaluate_risk(cleaned_wave.iloc[1], {"warning": 2.5, "danger": 4.0}),
            core.RISK_UNKNOWN,
        )


if __name__ == "__main__":
    unittest.main()
