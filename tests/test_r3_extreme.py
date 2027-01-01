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

from utils.core import (
    RISK_DANGER,
    RISK_SAFE,
    RISK_UNKNOWN,
    RISK_WARNING,
    build_anomaly_report,
    compute_quality_score,
    compute_wave_steepness,
    detect_frozen_sensor,
    detect_spikes,
    detect_steepness_anomalies,
    summarize_missing_runs,
    summarize_time_gaps,
)

ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = ROOT / "scripts" / "backtest_benchmark.py"


def _load_benchmark_module():
    spec = importlib.util.spec_from_file_location("backtest_benchmark_r3", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


benchmark = _load_benchmark_module()


class SteepnessAnomalyTests(unittest.TestCase):
    def test_steepness_formula_and_anomaly_detection(self):
        wave = pd.Series([3.0, 6.0, 1.0])
        period = pd.Series([8.0, 1.0, 10.0])
        steepness = compute_wave_steepness(wave, period)
        expected_first = 3.0 / (9.81 * 64.0 / (2.0 * math.pi))
        self.assertAlmostEqual(steepness.iloc[0], expected_first)
        self.assertGreater(steepness.iloc[1], 1.0)
        report = detect_steepness_anomalies(wave, period, max_steepness=0.1)
        self.assertEqual(report["checked_count"], 3)
        self.assertEqual(report["anomaly_count"], 1)
        self.assertEqual(report["anomaly_positions"], [1])
        self.assertAlmostEqual(report["anomaly_ratio"], 1.0 / 3.0)
        self.assertEqual(report["threshold_max"], 0.1)

    def test_steepness_empty_nan_and_invalid_inputs_are_safe(self):
        empty = detect_steepness_anomalies([], [])
        self.assertEqual(empty["checked_count"], 0)
        self.assertEqual(empty["anomaly_count"], 0)
        self.assertIsNone(empty["anomaly_ratio"])
        self.assertTrue(math.isnan(empty["max_steepness"]))
        all_nan = detect_steepness_anomalies([np.nan, np.nan], [np.nan, 0.0])
        self.assertEqual(all_nan["checked_count"], 0)
        single = detect_steepness_anomalies([1.0], [8.0])
        self.assertEqual(single["checked_count"], 1)
        with self.assertRaises(ValueError):
            detect_steepness_anomalies([1.0], [8.0], max_steepness=-1.0)
        with self.assertRaises(ValueError):
            compute_wave_steepness([1.0, 2.0], [8.0])


class FrozenSensorTests(unittest.TestCase):
    def test_identical_run_flagged_and_short_run_ignored(self):
        series = pd.Series([1.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 3.0])
        report = detect_frozen_sensor(series, min_run=6)
        self.assertEqual(report["frozen_run_count"], 1)
        self.assertEqual(report["longest_frozen_run"], 6)
        self.assertEqual(report["frozen_points"], 6)
        self.assertEqual(report["runs"], [{"start": 1, "end": 6, "length": 6}])
        short = detect_frozen_sensor([2.0] * 5, min_run=6)
        self.assertEqual(short["frozen_run_count"], 0)

    def test_nan_breaks_run_and_edge_inputs_are_safe(self):
        series = pd.Series([1.0, 1.0, 1.0, np.nan, 1.0, 1.0, 1.0])
        report = detect_frozen_sensor(series, min_run=3)
        self.assertEqual(report["frozen_run_count"], 2)
        self.assertEqual(report["runs"][0], {"start": 0, "end": 2, "length": 3})
        self.assertEqual(report["runs"][1], {"start": 4, "end": 6, "length": 3})
        self.assertEqual(detect_frozen_sensor([])["frozen_points"], 0)
        self.assertEqual(detect_frozen_sensor([5.0])["frozen_points"], 0)
        self.assertEqual(detect_frozen_sensor([np.nan, np.nan])["frozen_points"], 0)
        constant = detect_frozen_sensor([3.0] * 8, min_run=4)
        self.assertEqual(constant["frozen_points"], 8)
        with self.assertRaises(ValueError):
            detect_frozen_sensor([1.0, 1.0], min_run=1)


class SpikeAndGapTests(unittest.TestCase):
    def test_spikes_detect_adjacent_jumps_and_ignore_gaps(self):
        report = detect_spikes([1.0, 1.0, 1.0, 5.0, 1.0, 1.0], threshold=2.0)
        self.assertEqual(report["spike_count"], 2)
        self.assertEqual(report["spike_positions"], [3, 4])
        self.assertEqual(report["compared_count"], 5)
        self.assertEqual(report["max_abs_jump"], 4.0)
        gap = detect_spikes([1.0, np.nan, 9.0, 1.0], threshold=2.0)
        self.assertEqual(gap["spike_count"], 1)
        self.assertEqual(gap["spike_positions"], [3])
        constant = detect_spikes([2.0] * 5, threshold=1.0)
        self.assertEqual(constant["spike_count"], 0)
        empty = detect_spikes([], threshold=1.0)
        self.assertEqual(empty["spike_count"], 0)
        self.assertEqual(empty["compared_count"], 0)
        single = detect_spikes([1.0], param="Wave_Height_Significant")
        self.assertEqual(single["spike_count"], 0)
        self.assertEqual(single["threshold"], 2.5)
        with self.assertRaises(ValueError):
            detect_spikes([1.0, 2.0], threshold=-1.0)

    def test_direction_spikes_use_circular_angular_difference(self):
        wrap = detect_spikes(
            [359.0, 1.0, 359.0, 1.0] * 3,
            param="Wind_Direction",
        )
        self.assertEqual(wrap["spike_count"], 0)
        self.assertAlmostEqual(wrap["max_abs_jump"], 2.0)

        large = detect_spikes([350.0, 100.0, 350.0], param="Wave_Main_Direction")
        self.assertEqual(large["spike_count"], 2)
        self.assertAlmostEqual(large["max_abs_jump"], 110.0)

        current = detect_spikes([0.0, 360.0, 0.0], param="Current_Direction")
        self.assertEqual(current["spike_count"], 0)
        self.assertAlmostEqual(current["max_abs_jump"], 0.0)
        non_direction = detect_spikes([1.0, 359.0], threshold=90.0)
        self.assertEqual(non_direction["spike_count"], 1)

    def test_missing_runs_count_nan_and_sentinels(self):
        report = summarize_missing_runs([1.0, np.nan, -99.0, 2.0, np.nan, np.nan, 3.0])
        self.assertEqual(report["total_records"], 7)
        self.assertEqual(report["missing_count"], 4)
        self.assertEqual(report["missing_run_count"], 2)
        self.assertEqual(report["longest_missing_run"], 2)
        self.assertEqual(report["runs"][0], {"start": 1, "end": 2, "length": 2})
        self.assertEqual(summarize_missing_runs([])["missing_count"], 0)
        self.assertEqual(summarize_missing_runs([1.0])["missing_run_count"], 0)

    def test_time_gaps_summarize_missing_hours(self):
        times = pd.to_datetime([
            "2024-01-01 00:00", "2024-01-01 01:00", "2024-01-01 04:00",
            "2024-01-01 05:00",
        ])
        report = summarize_time_gaps(pd.Series(times), expected_freq="1h")
        self.assertEqual(report["timestamp_count"], 4)
        self.assertEqual(report["gap_count"], 1)
        self.assertEqual(report["total_missing_steps"], 2)
        self.assertEqual(report["max_missing_steps"], 2)
        self.assertEqual(report["gaps"][0]["missing_steps"], 2)
        self.assertEqual(report["gaps"][0]["previous"], "2024-01-01 01:00:00")
        shorthand = summarize_time_gaps(pd.Series(times), expected_freq="h")
        self.assertEqual(shorthand["total_missing_steps"], 2)
        self.assertEqual(summarize_time_gaps([])["gap_count"], 0)
        self.assertEqual(summarize_time_gaps([pd.Timestamp("2024-01-01")])["gap_count"], 0)
        with self.assertRaises(ValueError):
            summarize_time_gaps(pd.Series(times), expected_freq="bad")


class QualityScoreReportTests(unittest.TestCase):
    def test_quality_score_bounds_and_edge_cases(self):
        self.assertAlmostEqual(compute_quality_score(10, 0, 0), 100.0)
        self.assertAlmostEqual(compute_quality_score(10, 10, 0), 0.0)
        self.assertAlmostEqual(compute_quality_score(10, 5, 0), 50.0)
        self.assertAlmostEqual(compute_quality_score(10, 2, 3), 50.0)
        self.assertAlmostEqual(compute_quality_score(4, 3, 3), 0.0)
        self.assertAlmostEqual(compute_quality_score(0, 0, 0), 0.0)

    def test_build_anomaly_report_empty_and_normal(self):
        self.assertIsNone(build_anomaly_report(None)["overall_quality_score"])
        self.assertEqual(build_anomaly_report(pd.DataFrame())["rows"], 0)
        self.assertEqual(build_anomaly_report(pd.DataFrame(), ["x"])["parameters"], {})
        frame = pd.DataFrame({
            "time": pd.to_datetime([
                "2024-01-01 00:00", "2024-01-01 01:00", "2024-01-01 02:00",
                "2024-01-01 03:00", "2024-01-01 06:00",
            ]),
            "Wave_Height_Significant": [1.0, 1.0, 9.0, 9.0, 2.0],
            "Wave_Mean_Period": [8.0, 8.0, 1.0, 8.0, 8.0],
        })
        report = build_anomaly_report(frame)
        self.assertEqual(report["rows"], 5)
        self.assertIn("Wave_Height_Significant", report["parameters"])
        wave = report["parameters"]["Wave_Height_Significant"]
        self.assertEqual(wave["spikes"]["spike_count"], 2)
        self.assertEqual(report["wave_steepness"]["anomaly_count"], 1)
        self.assertEqual(report["time_gaps"]["total_missing_steps"], 2)
        self.assertGreaterEqual(report["overall_quality_score"], 0.0)
        self.assertLessEqual(report["overall_quality_score"], 100.0)
        self.assertEqual(build_anomaly_report(frame), report)

    def test_build_anomaly_report_constant_and_all_nan_are_safe(self):
        frame = pd.DataFrame({
            "time": pd.to_datetime(["2024-01-01 00:00"]),
            "Wave_Height_Significant": [np.nan],
            "Wind_Speed": [5.0],
        })
        report = build_anomaly_report(frame)
        self.assertEqual(report["parameters"]["Wind_Speed"]["frozen_sensor"]["frozen_points"], 0)
        self.assertEqual(report["parameters"]["Wave_Height_Significant"]["valid_count"], 0)
        constant_frame = pd.DataFrame({"Wind_Speed": [5.0] * 10})
        constant_report = build_anomaly_report(constant_frame)
        self.assertEqual(constant_report["parameters"]["Wind_Speed"]["frozen_sensor"]["frozen_points"], 10)
        self.assertEqual(constant_report["time_gaps"]["gap_count"], 0)


class StratifiedBenchmarkTests(unittest.TestCase):
    THRESHOLDS = {"warning": 2.0, "danger": 4.0}

    def test_false_negative_and_false_positive_rates(self):
        metrics = benchmark.compute_risk_metrics(
            [1.0, 3.0, 1.0, 5.0],
            [1.0, 1.0, 3.0, 5.0],
            self.THRESHOLDS,
        )
        self.assertAlmostEqual(metrics["false_negative_rate"], 0.5)
        self.assertAlmostEqual(metrics["false_positive_rate"], 0.5)
        self.assertAlmostEqual(metrics["specificity"], 0.5)

    def test_degenerate_all_safe_and_all_danger_confusion(self):
        all_safe = benchmark.compute_risk_metrics(
            [1.0, 1.5, 1.0], [1.0, 1.0, 1.5], self.THRESHOLDS
        )
        self.assertEqual(all_safe["binary_confusion_matrix"], {"tp": 0, "fp": 0, "fn": 0, "tn": 3})
        self.assertIsNone(all_safe["false_negative_rate"])
        self.assertEqual(all_safe["false_positive_rate"], 0.0)
        self.assertEqual(all_safe["specificity"], 1.0)

        all_danger = benchmark.compute_risk_metrics(
            [5.0, 4.5], [4.0, 6.0], self.THRESHOLDS
        )
        self.assertEqual(all_danger["binary_confusion_matrix"], {"tp": 2, "fp": 0, "fn": 0, "tn": 0})
        self.assertEqual(all_danger["false_negative_rate"], 0.0)
        self.assertIsNone(all_danger["false_positive_rate"])
        self.assertIsNone(all_danger["specificity"])

        missed = benchmark.compute_risk_metrics(
            [1.0, 4.0], [4.5, 1.0], self.THRESHOLDS
        )
        self.assertEqual(missed["binary_confusion_matrix"], {"tp": 0, "fp": 1, "fn": 1, "tn": 0})
        self.assertEqual(missed["false_negative_rate"], 1.0)
        self.assertEqual(missed["false_positive_rate"], 1.0)
        self.assertEqual(missed["specificity"], 0.0)
        self.assertEqual(missed["f1"], 0.0)

        missed_only = benchmark.compute_risk_metrics(
            [1.0, 1.0], [4.0, 1.0], self.THRESHOLDS
        )
        self.assertEqual(missed_only["binary_confusion_matrix"], {"tp": 0, "fp": 0, "fn": 1, "tn": 1})
        self.assertIsNone(missed_only["precision"])
        self.assertEqual(missed_only["f1"], 0.0)

        false_positive_only = benchmark.compute_risk_metrics(
            [4.0, 1.0], [1.0, 1.0], self.THRESHOLDS
        )
        self.assertEqual(false_positive_only["binary_confusion_matrix"], {"tp": 0, "fp": 1, "fn": 0, "tn": 1})
        self.assertIsNone(false_positive_only["recall"])
        self.assertEqual(false_positive_only["f1"], 0.0)

    def test_classify_season_months_and_invalid(self):
        for month in (1, 3, 10, 12):
            stamp = pd.Timestamp(year=2024, month=month, day=15)
            self.assertEqual(benchmark.classify_season(stamp), benchmark.SEASON_NORTHEAST)
        for month in (4, 7, 9):
            stamp = pd.Timestamp(year=2024, month=month, day=15)
            self.assertEqual(benchmark.classify_season(stamp), benchmark.SEASON_SOUTHWEST)
        self.assertEqual(benchmark.classify_season(None), benchmark.SEASON_UNKNOWN)
        self.assertEqual(benchmark.classify_season(pd.NaT), benchmark.SEASON_UNKNOWN)

    def test_stratified_metrics_by_sea_state_and_season(self):
        obs = [1.0, 3.0, 5.0, 1.0, 3.0, 5.0]
        pred = [1.0, 3.5, 5.0, 1.0, 2.5, 6.0]
        times = pd.to_datetime([
            "2024-01-15 00:00", "2024-01-15 01:00", "2024-01-15 02:00",
            "2024-07-15 00:00", "2024-07-15 01:00", "2024-07-15 02:00",
        ])
        stratified = benchmark.compute_stratified_metrics(
            pred, obs, self.THRESHOLDS, times
        )
        sea_state = stratified["sea_state"]
        self.assertEqual(sea_state[RISK_SAFE]["count"], 2)
        self.assertEqual(sea_state[RISK_WARNING]["count"], 2)
        self.assertEqual(sea_state[RISK_DANGER]["count"], 2)
        self.assertEqual(sea_state[RISK_UNKNOWN]["count"], 0)
        self.assertAlmostEqual(sea_state[RISK_SAFE]["regression"]["mae"], 0.0)
        self.assertAlmostEqual(sea_state[RISK_WARNING]["regression"]["mae"], 0.5)
        self.assertAlmostEqual(sea_state[RISK_DANGER]["regression"]["mae"], 0.5)
        season = stratified["season"]
        self.assertEqual(season[benchmark.SEASON_NORTHEAST]["count"], 3)
        self.assertEqual(season[benchmark.SEASON_SOUTHWEST]["count"], 3)
        self.assertEqual(season[benchmark.SEASON_UNKNOWN]["count"], 0)
        self.assertEqual(season[benchmark.SEASON_NORTHEAST]["risk"]["binary_confusion_matrix"]["tp"], 2)
        self.assertEqual(season[benchmark.SEASON_SOUTHWEST]["risk"]["binary_confusion_matrix"]["tp"], 2)
        self.assertEqual(season[benchmark.SEASON_SOUTHWEST]["risk"]["binary_confusion_matrix"]["fn"], 0)

    def test_stratified_metrics_handles_missing_values_and_empty(self):
        empty = benchmark.compute_stratified_metrics([], [], self.THRESHOLDS, None)
        for level in (RISK_SAFE, RISK_WARNING, RISK_DANGER, RISK_UNKNOWN):
            self.assertEqual(empty["sea_state"][level]["count"], 0)
            self.assertTrue(math.isnan(empty["sea_state"][level]["regression"]["mae"]))
        self.assertEqual(empty["season"][benchmark.SEASON_UNKNOWN]["count"], 0)
        unknown_season = benchmark.compute_stratified_metrics(
            [1.0, 3.0], [1.0, 3.0], self.THRESHOLDS, pd.to_datetime(["NaT", "NaT"])
        )
        self.assertEqual(unknown_season["season"][benchmark.SEASON_UNKNOWN]["count"], 2)
        masked = benchmark.compute_stratified_metrics(
            [np.nan, 3.0], [1.0, 3.0], self.THRESHOLDS, None
        )
        self.assertEqual(masked["sea_state"][RISK_SAFE]["count"], 0)
        self.assertEqual(masked["sea_state"][RISK_WARNING]["count"], 1)
        with self.assertRaises(ValueError):
            benchmark.compute_stratified_metrics([1.0], [1.0], self.THRESHOLDS, [pd.Timestamp("2024-01-01")] * 2)

    def test_evaluate_backtest_includes_stratified_and_times(self):
        series = [1.0, 1.2, 3.0, 4.5, 1.0]
        times = pd.to_datetime([
            "2024-01-01 00:00", "2024-01-01 01:00", "2024-01-01 02:00",
            "2024-07-01 00:00", "2024-07-01 01:00",
        ])
        result = benchmark.evaluate_backtest(
            series=series,
            model="persistence",
            horizon=1,
            params={},
            thresholds=self.THRESHOLDS,
            times=times,
        )
        self.assertIn("stratified", result)
        season = result["stratified"]["season"]
        winter_count = season[benchmark.SEASON_NORTHEAST]["count"]
        summer_count = season[benchmark.SEASON_SOUTHWEST]["count"]
        self.assertEqual(winter_count + summer_count, result["regression"]["count"])
        self.assertEqual(winter_count, 2)
        self.assertEqual(summer_count, 1)
        empty = benchmark.evaluate_backtest(
            series=series, model="persistence", horizon=10, params={},
            thresholds=self.THRESHOLDS, times=times,
        )
        self.assertEqual(empty["stratified"]["season"][benchmark.SEASON_NORTHEAST]["count"], 0)


class StratifiedCliDeterminismTests(unittest.TestCase):
    def _run(self, *args):
        result = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), *args],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return result

    def test_cli_stratified_outputs_are_byte_identical(self):
        with tempfile.TemporaryDirectory() as tmp:
            first_dir = os.path.join(tmp, "first")
            second_dir = os.path.join(tmp, "second")
            for output in (first_dir, second_dir):
                self._run("--hours", "96", "--output", output)
            first_json = Path(first_dir, "backtest_results.json").read_bytes()
            second_json = Path(second_dir, "backtest_results.json").read_bytes()
            first_md = Path(first_dir, "backtest_report.md").read_bytes()
            second_md = Path(second_dir, "backtest_report.md").read_bytes()
            self.assertEqual(first_json, second_json)
            self.assertEqual(first_md, second_md)

            results = json.loads(first_json.decode("utf-8"))
            self.assertIn("stratification", results["metadata"])
            self.assertEqual(
                results["metadata"]["stratification"]["season_reference_time"],
                "forecast_target_time",
            )
            for row in results["metrics"]:
                self.assertIn("stratified", row)
                self.assertIn("sea_state", row["stratified"])
                self.assertIn("season", row["stratified"])
                self.assertIn("false_negative_rate", row["risk"])
                self.assertIn("false_positive_rate", row["risk"])
                self.assertIn(RISK_SAFE, row["stratified"]["sea_state"])
                self.assertIn(RISK_WARNING, row["stratified"]["sea_state"])
                self.assertIn(RISK_DANGER, row["stratified"]["sea_state"])
            report = first_md.decode("utf-8")
            self.assertIn("極端事件漏報率與誤報率", report)
            self.assertIn("海況分級切片指標", report)
            self.assertIn("季節切片指標", report)
            self.assertIn("東北季風季", report)
            self.assertIn("西南季風／颱風季", report)


if __name__ == "__main__":
    unittest.main()
