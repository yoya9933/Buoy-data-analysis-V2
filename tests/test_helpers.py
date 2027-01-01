import functools
import importlib
import os
import sys
import tempfile
import types
import unittest

import numpy as np
import pandas as pd


class _SessionState(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name, value):
        self[name] = value


def _install_streamlit_stub():
    if "streamlit" in sys.modules:
        return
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

    stub.cache_data = _Cache()
    stub.cache_resource = _Cache()
    stub.session_state = _SessionState(devices=[])
    stub.expander = lambda *a, **k: None
    stub.info = lambda *a, **k: None
    stub.error = lambda *a, **k: None
    stub.warning = lambda *a, **k: None
    stub.stop = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("st.stop called"))
    sys.modules["streamlit"] = stub


_install_streamlit_stub()
import utils.helpers as helpers  # noqa: E402


def _write_csv(path, text, encoding="utf-8"):
    with open(path, "w", encoding=encoding, newline="") as handle:
        handle.write(text)


class LoadSingleFileTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _path(self, name):
        return os.path.join(self.tmp.name, name)

    def test_cleaning_of_sentinels_and_chinese_headers(self):
        path = self._path("202401.csv")
        _write_csv(
            path,
            "時間,示性波高,風速\n"
            "2024-01-01 00:00:00,1.5,5\n"
            "2024-01-01 01:00:00,-99,-999\n"
            "2024-01-01 02:00:00,999,abc\n",
        )
        frame = helpers.load_single_file(path)
        self.assertIsNotNone(frame)
        self.assertIn("time", frame.columns)
        self.assertIn("Wave_Height_Significant", frame.columns)
        self.assertIn("Wind_Speed", frame.columns)
        self.assertEqual(len(frame), 3)
        self.assertEqual(frame["time"].iloc[0], pd.Timestamp("2024-01-01 00:00:00"))
        self.assertAlmostEqual(frame["Wave_Height_Significant"].iloc[0], 1.5)
        self.assertTrue(pd.isna(frame["Wave_Height_Significant"].iloc[1]))
        self.assertTrue(pd.isna(frame["Wave_Height_Significant"].iloc[2]))
        self.assertTrue(pd.isna(frame["Wind_Speed"].iloc[1]))
        self.assertTrue(pd.isna(frame["Wind_Speed"].iloc[2]))

    def test_timezone_offsets_normalized_to_local_naive(self):
        path = self._path("tz.csv")
        _write_csv(
            path,
            "time,Wave_Height_Significant\n"
            "2023-12-31T16:00:00Z,1.0\n"
            "2024-01-01T08:00:00+08:00,2.0\n",
        )
        frame = helpers.load_single_file(path)
        self.assertIsNotNone(frame)
        self.assertIsNone(frame["time"].dt.tz)
        self.assertEqual(frame["time"].iloc[0], pd.Timestamp("2024-01-01 00:00:00"))
        self.assertEqual(frame["time"].iloc[1], pd.Timestamp("2024-01-01 08:00:00"))

    def test_invalid_rows_and_missing_file_return_none(self):
        path = self._path("bad.csv")
        _write_csv(path, "time,Wave_Height_Significant\nnot-a-date,1.0\n")
        self.assertIsNone(helpers.load_single_file(path))
        self.assertIsNone(helpers.load_single_file(self._path("absent.csv")))

    def test_empty_csv_returns_none(self):
        path = self._path("empty.csv")
        _write_csv(path, "")
        self.assertIsNone(helpers.load_single_file(path))


class LoadYearAndPredictionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.station = os.path.join(self.tmp.name, "TestBuoy")
        os.makedirs(self.station)

    def test_load_year_combines_months_sorted_and_unique(self):
        _write_csv(
            os.path.join(self.station, "202402.csv"),
            "time,Wave_Height_Significant\n2024-02-01 00:00:00,2.0\n",
        )
        _write_csv(
            os.path.join(self.station, "202401.csv"),
            "time,Wave_Height_Significant\n2024-01-01 00:00:00,1.0\n"
            "2024-02-01 00:00:00,9.0\n",
        )
        frame = helpers.load_year_data(self.tmp.name, "TestBuoy", 2024)
        self.assertIsNotNone(frame)
        self.assertEqual(len(frame), 2)
        self.assertTrue(frame["time"].is_monotonic_increasing)
        self.assertAlmostEqual(frame["Wave_Height_Significant"].iloc[1], 2.0)
        self.assertIsNone(helpers.load_year_data(self.tmp.name, "TestBuoy", 2023))

    def test_load_year_standalone_csv_fallback_by_year(self):
        root = os.path.join(self.tmp.name, "standalone")
        os.makedirs(root)
        _write_csv(
            os.path.join(root, "StandAlone資料浮標.csv"),
            "time,Wave_Height_Significant\n"
            "2023-12-31 23:00:00,4.0\n"
            "2024-01-01 00:00:00,1.0\n",
        )
        frame = helpers.load_year_data(root, "StandAlone", 2024)
        self.assertIsNotNone(frame)
        self.assertEqual(len(frame), 1)
        self.assertEqual(frame["time"].iloc[0], pd.Timestamp("2024-01-01 00:00:00"))

    def test_prediction_page_timezone_and_inclusive_date_filter(self):
        _write_csv(
            os.path.join(self.station, "202401.csv"),
            "time,Wave_Height_Significant\n"
            "2023-12-31T16:00:00Z,5.0\n"
            "2024-01-01T16:00:00Z,6.0\n"
            "2024-01-02T16:00:00Z,7.0\n",
        )
        old_path = helpers.BASE_DATA_PATH_FROM_CONFIG
        helpers.BASE_DATA_PATH_FROM_CONFIG = self.tmp.name
        self.addCleanup(setattr, helpers, "BASE_DATA_PATH_FROM_CONFIG", old_path)

        start = pd.Timestamp("2024-01-02 00:00:00", tz="Asia/Taipei")
        end = pd.Timestamp("2024-01-02 00:00:00", tz="Asia/Taipei")
        result = helpers.load_data_for_prediction_page("TestBuoy", "Wave_Height_Significant", start, end)
        self.assertFalse(result.empty)
        self.assertEqual(list(result.columns), ["ds", "y"])
        self.assertEqual(result["ds"].iloc[0], pd.Timestamp("2024-01-02 00:00:00"))
        self.assertAlmostEqual(result["y"].iloc[0], 6.0)
        self.assertEqual(len(result), 1)


class WindroseNavigabilityTests(unittest.TestCase):
    def test_prepare_windrose_wraps_north_band(self):
        frame = pd.DataFrame({
            "Wind_Speed": [5.0, 5.0, 5.0, 5.0],
            "Wind_Direction": [0.0, 350.0, 90.0, 180.0],
        })
        rose = helpers.prepare_windrose_data(frame)
        self.assertIsNotNone(rose)
        totals = rose.groupby("direction_bin", observed=True)["frequency"].sum()
        self.assertEqual(int(totals["N"]), 2)
        self.assertEqual(int(totals["E"]), 1)
        self.assertEqual(int(totals["S"]), 1)
        self.assertAlmostEqual(rose["percentage"].sum(), 100.0, places=4)
        self.assertIsNone(helpers.prepare_windrose_data(None))

    def test_analyze_navigability_delegates_with_clean_rules(self):
        frame = pd.DataFrame({
            "Wave_Height_Significant": [1.0, 3.0, -99.0],
            "Wind_Speed": [5.0, 5.0, 5.0],
        })
        self.assertAlmostEqual(helpers.analyze_navigability(frame, 3.0, 10.0), 50.0)
        self.assertTrue(np.isnan(helpers.analyze_navigability(pd.DataFrame(), 3.0, 10.0)))

    def test_batch_process_handles_multiple_months_and_missing_locations(self):
        station = os.path.join(self.tmp.name if hasattr(self, "tmp") else tempfile.mkdtemp(), "DemoStn")
        self.addCleanup(lambda: __import__("shutil").rmtree(os.path.dirname(station), ignore_errors=True))
        os.makedirs(station)
        _write_csv(
            os.path.join(station, "202401.csv"),
            "time,Wave_Height_Significant,Wind_Speed\n"
            "2024-01-01 00:00:00,1.0,5.0\n"
            "2024-01-02 00:00:00,4.0,5.0\n",
        )
        _write_csv(
            os.path.join(station, "202402.csv"),
            "time,Wave_Height_Significant,Wind_Speed\n"
            "2024-02-01 00:00:00,1.0,5.0\n",
        )
        base = os.path.dirname(station)
        old_path = helpers.BASE_DATA_PATH_FROM_CONFIG
        helpers.BASE_DATA_PATH_FROM_CONFIG = base
        self.addCleanup(setattr, helpers, "BASE_DATA_PATH_FROM_CONFIG", old_path)

        result, missing = helpers.batch_process_all_data(base, ["DemoStn", "NoSuch"], [2024], 3.0, 10.0)
        self.assertEqual(missing, ["NoSuch"])
        self.assertEqual(set(result["月份"].tolist()), {1, 2})
        self.assertEqual(set(result["年月"].tolist()), {"2024-01", "2024-02"})
        jan = result[result["月份"] == 1].iloc[0]
        feb = result[result["月份"] == 2].iloc[0]
        self.assertAlmostEqual(jan["可航行時間比例(%)"], 50.0)
        self.assertAlmostEqual(feb["可航行時間比例(%)"], 100.0)
        self.assertTrue((result["地點"] == "DemoStn").all())

    def test_analyze_data_quality_delegates(self):
        frame = pd.DataFrame({"Wave_Height_Significant": [1.0, -99.0]})
        report = helpers.analyze_data_quality(frame)
        self.assertIn("Wave_Height_Significant", report)
        self.assertEqual(report["Wave_Height_Significant"]["missing_count"], 1)
        self.assertEqual(helpers.analyze_data_quality(pd.DataFrame()), {})


if __name__ == "__main__":
    unittest.main()
