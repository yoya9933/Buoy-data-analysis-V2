import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = ROOT / "scripts" / "backtest_benchmark.py"


def _load_benchmark_module():
    spec = importlib.util.spec_from_file_location("backtest_benchmark", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


benchmark = _load_benchmark_module()


class PredictorTests(unittest.TestCase):
    def test_persistence_and_moving_average_shapes_and_values(self):
        values = [1.0, 2.0, 3.0, 4.0, 5.0]
        np.testing.assert_allclose(benchmark.predict_persistence(values), values)
        average = benchmark.predict_moving_average(values, window=2)
        self.assertTrue(math.isnan(average[0]))
        np.testing.assert_allclose(average[1:], [1.5, 2.5, 3.5, 4.5])
        short = benchmark.predict_moving_average([1.0], window=3)
        self.assertTrue(math.isnan(short[0]))

    def test_exponential_smoothing_is_causal(self):
        values = np.array([2.0, 4.0, 6.0])
        smoothed = benchmark.predict_exponential_smoothing(values, alpha=0.5)
        np.testing.assert_allclose(smoothed, [2.0, 3.0, 4.5])
        with self.assertRaises(ValueError):
            benchmark.predict_exponential_smoothing(values, alpha=0.0)

    def test_linear_trend_extrapolates_exactly_and_respects_horizon(self):
        ramp = np.arange(1.0, 11.0)
        prediction_h1 = benchmark.predict_linear_trend(ramp, window=3, horizon=1)
        self.assertTrue(np.isnan(prediction_h1[1]))
        np.testing.assert_allclose(prediction_h1[2:], np.arange(4.0, 12.0))
        prediction_h3 = benchmark.predict_linear_trend(ramp, window=3, horizon=3)
        np.testing.assert_allclose(prediction_h3[2:], np.arange(6.0, 14.0))
        with self.assertRaises(ValueError):
            benchmark.predict_linear_trend(ramp, window=1, horizon=1)

    def test_non_finite_window_is_not_predicted(self):
        values = [1.0, np.nan, 3.0, 4.0]
        average = benchmark.predict_moving_average(values, window=2)
        self.assertTrue(np.isnan(average[1]))
        self.assertTrue(np.isnan(average[2]))
        self.assertAlmostEqual(average[3], 3.5)
        trend = benchmark.predict_linear_trend(values, window=2, horizon=1)
        self.assertTrue(math.isnan(trend[1]))
        self.assertTrue(math.isnan(trend[2]))
        self.assertAlmostEqual(trend[3], 5.0)


class RiskMetricsTests(unittest.TestCase):
    THRESHOLDS = {"warning": 2.0, "danger": 4.0}

    def test_precision_recall_f1_and_confusion_matrix(self):
        actual = [1.0, 1.0, 3.0, 5.0]
        predicted = [1.0, 3.0, 1.0, 5.0]
        metrics = benchmark.compute_risk_metrics(predicted, actual, self.THRESHOLDS)
        self.assertEqual(metrics["count"], 4)
        self.assertEqual(metrics["binary_confusion_matrix"], {"tp": 1, "fp": 1, "fn": 1, "tn": 1})
        self.assertAlmostEqual(metrics["precision"], 0.5)
        self.assertAlmostEqual(metrics["recall"], 0.5)
        self.assertAlmostEqual(metrics["f1"], 0.5)
        self.assertAlmostEqual(metrics["accuracy"], 0.5)
        self.assertAlmostEqual(metrics["level_hit_rate"], 0.5)
        matrix = metrics["confusion_matrix"]
        self.assertEqual(matrix["labels"], ["安全", "警告", "危險", "未知"])
        # 實際安全 -> 預測安全 1、警告 1；實際警告 -> 預測安全 1；實際危險 -> 預測危險 1
        self.assertEqual(matrix["matrix"][0][0], 1)
        self.assertEqual(matrix["matrix"][0][1], 1)
        self.assertEqual(matrix["matrix"][1][0], 1)
        self.assertEqual(matrix["matrix"][2][2], 1)

    def test_no_events_yields_none_ratios_and_masks_non_finite(self):
        metrics = benchmark.compute_risk_metrics(
            [np.nan, 1.0, 1.5],
            [2.0, 1.0, np.nan],
            self.THRESHOLDS,
        )
        self.assertEqual(metrics["count"], 1)
        self.assertIsNone(metrics["precision"])
        self.assertIsNone(metrics["recall"])
        self.assertIsNone(metrics["f1"])
        self.assertEqual(metrics["binary_confusion_matrix"]["tn"], 1)
        with self.assertRaises(ValueError):
            benchmark.compute_risk_metrics([1.0, 2.0], [1.0], self.THRESHOLDS)


class DatasetTests(unittest.TestCase):
    def test_demo_dataset_is_deterministic_and_triggers_warning_and_danger(self):
        first = benchmark.generate_benchmark_demo_data(hours=120, seed=11)
        second = benchmark.generate_benchmark_demo_data(hours=120, seed=11)
        pd.testing.assert_frame_equal(first, second)
        self.assertEqual(len(first), 120)
        self.assertGreater(first["Wave_Height_Significant"].max(), 4.0)
        self.assertGreater(first["Wind_Speed"].max(), 17.0)

    def test_load_three_line_fetch_csv_with_sentinels(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "sample.csv")
            with open(path, "w", encoding="utf-8", newline="") as handle:
                handle.write("測站編號,時間,示性波高,風速\n")
                handle.write("StationID,time,Wave_Height_Significant,Wind_Speed\n")
                handle.write(",UTC+8,m,m/s\n")
                handle.write("1456,2024-01-01T00:00:00Z,1.5,5\n")
                handle.write("1456,2024-01-01T01:00:00+08:00,-99,abc\n")
                handle.write("1456,2024-01-01T01:00:00+08:00,2.5,7\n")
            frame = benchmark.load_observations_csv(path)
            self.assertEqual(len(frame), 2)
            self.assertEqual(frame["time"].iloc[0], pd.Timestamp("2024-01-01 01:00:00"))
            self.assertEqual(frame["time"].iloc[1], pd.Timestamp("2024-01-01 08:00:00"))
            self.assertAlmostEqual(frame["Wave_Height_Significant"].iloc[0], 2.5)
            self.assertAlmostEqual(frame["Wind_Speed"].iloc[0], 7.0)
            self.assertAlmostEqual(frame["Wave_Height_Significant"].iloc[1], 1.5)
            self.assertAlmostEqual(frame["Wind_Speed"].iloc[1], 5.0)

    def test_load_multistation_csv_filters_or_auto_selects_before_dedup(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "multistation.csv")
            with open(path, "w", encoding="utf-8", newline="") as handle:
                handle.write("StationID,time,Wave_Height_Significant,Wind_Speed\n")
                handle.write("A,2024-01-01 00:00:00,1.0,5.0\n")
                handle.write("B,2024-01-01 00:00:00,9.0,9.0\n")
                handle.write("B,2024-01-01 01:00:00,2.0,6.0\n")
                handle.write("A,2024-01-01 01:00:00,1.2,5.2\n")
                handle.write("B,2024-01-01 02:00:00,3.0,7.0\n")
                handle.write("B,2024-01-01 02:00:00,3.5,7.5\n")
                handle.write("A,2024-01-01 03:00:00,1.3,5.3\n")

            auto = benchmark.load_observations_csv(path)
            self.assertEqual(auto.attrs["station"]["id"], "B")
            self.assertEqual(auto.attrs["station"]["selection"], "auto")
            self.assertEqual(auto.attrs["station"]["station_count"], 2)
            self.assertEqual(len(auto), 3)
            self.assertEqual(
                auto["Wave_Height_Significant"].tolist(),
                [9.0, 2.0, 3.5],
            )

            explicit = benchmark.load_observations_csv(path, station="A")
            self.assertEqual(explicit.attrs["station"]["id"], "A")
            self.assertEqual(explicit.attrs["station"]["selection"], "explicit")
            self.assertEqual(len(explicit), 3)
            self.assertEqual(
                explicit["Wave_Height_Significant"].tolist(),
                [1.0, 1.2, 1.3],
            )
            with self.assertRaises(ValueError):
                benchmark.load_observations_csv(path, station="Z")

            results = benchmark.run_benchmark(
                frame=auto,
                targets=["Wave_Height_Significant"],
                horizons=[1],
                models=["persistence"],
                thresholds_map=benchmark.DEFAULT_RISK_THRESHOLDS,
                model_params={"persistence": {}},
                source_description="CSV:multistation.csv",
            )
            self.assertEqual(results["metadata"]["station"]["id"], "B")
            report = benchmark.build_markdown_report(results)
            self.assertIn("測站：B", report)
            self.assertIn("2 個測站", report)
            self.assertIn("自動選取", report)

    def test_load_csv_cleans_all_requested_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "custom_targets.csv")
            with open(path, "w", encoding="utf-8", newline="") as handle:
                handle.write("time,Air_Pressure,Sea_Temperature\n")
                handle.write("2024-01-01 00:00:00,1010.5,25.0\n")
                handle.write("2024-01-01 01:00:00,,26.5\n")
                handle.write("2024-01-01 02:00:00,1011.0, \n")
            frame = benchmark.load_observations_csv(
                path,
                targets=("Air_Pressure", "Sea_Temperature"),
            )
            self.assertAlmostEqual(frame["Air_Pressure"].iloc[0], 1010.5)
            self.assertTrue(pd.isna(frame["Air_Pressure"].iloc[1]))
            self.assertAlmostEqual(frame["Sea_Temperature"].iloc[1], 26.5)
            self.assertTrue(pd.isna(frame["Sea_Temperature"].iloc[2]))

    def test_load_csv_missing_time_header_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "bad.csv")
            with open(path, "w", encoding="utf-8", newline="") as handle:
                handle.write("a,b\n1,2\n")
            with self.assertRaises(ValueError):
                benchmark.load_observations_csv(path)

    def test_evaluate_backtest_aligns_horizon_by_elapsed_time(self):
        series = [1.0, 2.0, 10.0, 4.0]
        times = pd.to_datetime([
            "2024-01-01 00:00", "2024-01-01 01:00",
            "2024-01-01 03:00", "2024-01-01 04:00",
        ])
        result = benchmark.evaluate_backtest(
            series=series,
            model="persistence",
            horizon=1,
            params={},
            thresholds={"warning": 3.0, "danger": 8.0},
            times=times,
        )
        self.assertEqual(result["regression"]["count"], 2)
        self.assertAlmostEqual(result["regression"]["mae"], 3.5)
        self.assertEqual(result["risk"]["count"], 2)
        self.assertEqual(result["risk"]["binary_confusion_matrix"]["tp"], 1)
        self.assertEqual(result["risk"]["binary_confusion_matrix"]["tn"], 1)

        horizon_two = benchmark.evaluate_backtest(
            series=[1.0, 2.0, 3.0, 4.0],
            model="persistence",
            horizon=2,
            params={},
            thresholds={"warning": 5.0, "danger": 8.0},
            times=pd.to_datetime([
                "2024-01-01 00:00", "2024-01-01 01:00",
                "2024-01-01 02:00", "2024-01-01 04:00",
            ]),
        )
        self.assertEqual(horizon_two["regression"]["count"], 2)
        self.assertAlmostEqual(horizon_two["regression"]["mae"], 1.5)


class CliTests(unittest.TestCase):
    def _run(self, *args):
        result = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), *args],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return result

    def test_cli_writes_deterministic_json_and_markdown(self):
        with tempfile.TemporaryDirectory() as tmp:
            first_dir = os.path.join(tmp, "first")
            second_dir = os.path.join(tmp, "second")
            for output in (first_dir, second_dir):
                self._run("--hours", "120", "--output", output)
            first_json = Path(first_dir, "backtest_results.json").read_bytes()
            second_json = Path(second_dir, "backtest_results.json").read_bytes()
            first_md = Path(first_dir, "backtest_report.md").read_bytes()
            second_md = Path(second_dir, "backtest_report.md").read_bytes()
            self.assertEqual(first_json, second_json)
            self.assertEqual(first_md, second_md)

            results = json.loads(first_json.decode("utf-8"))
            self.assertEqual(results["metadata"]["targets"], ["Wave_Height_Significant", "Wind_Speed"])
            self.assertEqual(results["metadata"]["horizons_hours"], [1, 3, 6, 12])
            self.assertEqual(len(results["metrics"]), 2 * 4 * 4)
            for row in results["metrics"]:
                self.assertIn("mae", row["regression"])
                self.assertIn("rmse", row["regression"])
                self.assertIn("bias", row["regression"])
                self.assertIn("pearson_r", row["regression"])
                self.assertIn("confusion_matrix", row["risk"])
                self.assertIn("precision", row["risk"])
                self.assertIn("recall", row["risk"])
                self.assertIn("f1", row["risk"])
            report = first_md.decode("utf-8")
            self.assertIn("海況預報多基線回測評測報告", report)
            self.assertIn("Persistence 持續法", report)
            self.assertIn("風險分級混淆矩陣", report)

    def test_cli_accepts_real_csv_and_json_file_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = os.path.join(tmp, "observations.csv")
            rows = ["time,Wave_Height_Significant,Wind_Speed"]
            for hour in range(48):
                wave = 1.0 + 0.1 * math.sin(hour / 3.0)
                wind = 5.0 + 2.0 * math.cos(hour / 4.0)
                rows.append(
                    f"2024-01-{1 + hour // 24:02d} {hour % 24:02d}:00:00,{wave:.4f},{wind:.4f}"
                )
            with open(csv_path, "w", encoding="utf-8") as handle:
                handle.write("\n".join(rows) + "\n")
            json_path = os.path.join(tmp, "custom", "result.json")
            self._run(
                "--csv", csv_path,
                "--targets", "Wave_Height_Significant",
                "--horizons", "1,6",
                "--output", json_path,
            )
            self.assertTrue(os.path.exists(json_path))
            self.assertTrue(os.path.exists(os.path.join(tmp, "custom", "result.md")))
            results = json.loads(Path(json_path).read_text(encoding="utf-8"))
            self.assertEqual(results["metadata"]["source"], "CSV:observations.csv")
            self.assertEqual(results["metadata"]["rows"], 48)
            self.assertEqual(results["metadata"]["targets"], ["Wave_Height_Significant"])
            self.assertEqual(len(results["metrics"]), 1 * 2 * 4)

    def test_cli_station_selection_and_custom_target_cleaning(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = os.path.join(tmp, "multistation.csv")
            rows = ["StationID,time,Air_Pressure"]
            for hour in range(48):
                station = "A" if hour % 2 == 0 else "B"
                pressure = "" if hour == 0 else f"{1010.0 + 0.1 * hour:.3f}"
                rows.append(f"{station},2024-01-{1 + hour // 24:02d} {hour % 24:02d}:00:00,{pressure}")
            with open(csv_path, "w", encoding="utf-8") as handle:
                handle.write("\n".join(rows) + "\n")
            output = os.path.join(tmp, "station_output")
            self._run(
                "--csv", csv_path,
                "--station", "A",
                "--targets", "Air_Pressure",
                "--horizons", "1",
                "--walk-forward",
                "--walk-forward-splits", "2",
                "--bootstrap-samples", "10",
                "--output", output,
            )
            results = json.loads(
                Path(output, "backtest_results.json").read_text(encoding="utf-8")
            )
            self.assertEqual(results["metadata"]["station"]["id"], "A")
            self.assertEqual(results["metadata"]["station"]["selection"], "explicit")
            self.assertEqual(results["metadata"]["rows"], 24)
            self.assertEqual(results["metadata"]["targets"], ["Air_Pressure"])
            report = Path(output, "backtest_report.md").read_text(encoding="utf-8")
            self.assertIn("測站：A", report)
            self.assertIn("由 --station 指定", report)

    def test_cli_rejects_unknown_model(self):
        result = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "--models", "nope", "--output", tempfile.gettempdir()],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(result.returncode, 0)


if __name__ == "__main__":
    unittest.main()
