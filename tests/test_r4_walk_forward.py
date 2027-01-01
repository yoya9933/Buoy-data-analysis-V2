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

from utils.core import generate_walk_forward_splits
from utils.stats import (
    block_bootstrap_ci,
    block_bootstrap_metric_ci,
    diebold_mariano_test,
    newey_west_long_run_variance,
)

ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = ROOT / "scripts" / "backtest_benchmark.py"


def _load_benchmark_module():
    spec = importlib.util.spec_from_file_location("backtest_benchmark_r4", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


benchmark = _load_benchmark_module()


class WalkForwardSplitTests(unittest.TestCase):
    def test_expanding_splits_have_no_leakage_and_cover_tail(self):
        splits = generate_walk_forward_splits(
            n_samples=100, n_splits=5, gap=4, mode="expanding"
        )
        self.assertEqual(len(splits), 5)
        for index, fold in enumerate(splits):
            self.assertEqual(fold["fold"], index)
            self.assertEqual(fold["mode"], "expanding")
            self.assertEqual(fold["gap"], 4)
            self.assertEqual(fold["test_size"], 16)
            self.assertEqual(fold["train_start"], 0)
            self.assertEqual(fold["train_end"], fold["test_start"] - 4)
            self.assertEqual(fold["train_size"], fold["train_end"])
            np.testing.assert_array_equal(
                fold["train_indices"], np.arange(0, fold["train_end"])
            )
            np.testing.assert_array_equal(
                fold["test_indices"],
                np.arange(fold["test_start"], fold["test_end"]),
            )
            self.assertEqual(
                np.intersect1d(fold["train_indices"], fold["test_indices"]).size, 0
            )
            self.assertLess(fold["train_indices"].max(), fold["test_indices"].min())
            self.assertLessEqual(fold["train_end"], fold["test_start"] - 4)
        self.assertEqual(splits[0]["test_start"], 20)
        self.assertEqual(splits[-1]["test_end"], 100)
        for left, right in zip(splits, splits[1:]):
            self.assertEqual(left["test_end"], right["test_start"])

    def test_rolling_splits_keep_fixed_window(self):
        splits = generate_walk_forward_splits(
            n_samples=120,
            n_splits=4,
            test_size=20,
            gap=3,
            mode="rolling",
            train_window=30,
        )
        self.assertEqual(len(splits), 4)
        for fold in splits:
            self.assertEqual(fold["mode"], "rolling")
            self.assertEqual(fold["train_size"], 30)
            self.assertEqual(fold["train_start"], fold["train_end"] - 30)
            self.assertGreaterEqual(fold["train_start"], 0)
            self.assertEqual(fold["train_end"], fold["test_start"] - 3)
            self.assertEqual(fold["test_size"], 20)
            self.assertEqual(
                np.intersect1d(fold["train_indices"], fold["test_indices"]).size, 0
            )
        self.assertEqual(splits[-1]["test_end"], 120)

    def test_embargo_alias_and_horizon_label_separation(self):
        by_gap = generate_walk_forward_splits(80, n_splits=3, gap=2)
        by_embargo = generate_walk_forward_splits(80, n_splits=3, embargo=5)
        both = generate_walk_forward_splits(80, n_splits=3, gap=2, embargo=5)
        self.assertEqual(by_embargo[0]["gap"], 5)
        self.assertEqual(both[0]["gap"], 5)
        self.assertEqual(by_gap[0]["gap"], 2)
        for fold in by_embargo:
            self.assertLessEqual(fold["train_end"], fold["test_start"] - 5)

        horizon = 6
        n_pairs = 100 - horizon
        splits = generate_walk_forward_splits(
            n_samples=n_pairs, n_splits=4, gap=horizon
        )
        for fold in splits:
            train_label_end = fold["train_end"] - 1 + horizon
            test_target_start = fold["test_start"] + horizon
            self.assertLess(train_label_end, test_target_start)
            self.assertLessEqual(fold["test_end"] + horizon, 100)

    def test_invalid_split_arguments_raise(self):
        with self.assertRaises(ValueError):
            generate_walk_forward_splits(1)
        with self.assertRaises(ValueError):
            generate_walk_forward_splits(20, n_splits=0)
        with self.assertRaises(ValueError):
            generate_walk_forward_splits(20, gap=-1)
        with self.assertRaises(ValueError):
            generate_walk_forward_splits(20, mode="sliding")
        with self.assertRaises(ValueError):
            generate_walk_forward_splits(20, n_splits=5, gap=5, test_size=4)
        with self.assertRaises(ValueError):
            generate_walk_forward_splits(10, n_splits=2, test_size=0)
        with self.assertRaises(ValueError):
            generate_walk_forward_splits(
                60, n_splits=3, mode="rolling", train_window=50
            )
        with self.assertRaises(ValueError):
            generate_walk_forward_splits(60, min_train_size=0)


class BlockBootstrapTests(unittest.TestCase):
    def test_bootstrap_ci_deterministic_and_bounded(self):
        actual = np.linspace(1.0, 3.0, 240)
        predicted = actual + np.sin(np.arange(240) / 5.0) * 0.2
        first = block_bootstrap_ci(
            predicted,
            actual,
            metric="mae",
            n_boot=200,
            block_length=12,
            seed=42,
        )
        second = block_bootstrap_ci(
            predicted,
            actual,
            metric="mae",
            n_boot=200,
            block_length=12,
            seed=42,
        )
        self.assertEqual(first, second)
        self.assertEqual(first["metric"], "mae")
        self.assertEqual(first["count"], 240)
        self.assertEqual(first["n_boot"], 200)
        self.assertEqual(first["block_length"], 12)
        self.assertEqual(first["seed"], 42)
        self.assertAlmostEqual(
            first["estimate"],
            float(np.mean(np.abs(predicted - actual))),
        )
        self.assertLessEqual(first["ci_low"], first["ci_high"])
        self.assertTrue(math.isfinite(first["ci_low"]))
        self.assertTrue(math.isfinite(first["ci_high"]))

        rmse_ci = block_bootstrap_ci(
            predicted,
            actual,
            metric="rmse",
            n_boot=50,
            block_length=96,
            seed=7,
        )
        self.assertEqual(rmse_ci["metric"], "rmse")
        self.assertEqual(rmse_ci["block_length"], 96)
        self.assertAlmostEqual(
            rmse_ci["estimate"],
            float(np.sqrt(np.mean((predicted - actual) ** 2))),
        )
        self.assertLessEqual(rmse_ci["ci_low"], rmse_ci["ci_high"])

    def test_bootstrap_handles_empty_non_finite_and_invalid(self):
        empty = block_bootstrap_ci([np.nan, 1.0], [2.0, np.nan], metric="mae")
        self.assertEqual(empty["count"], 0)
        self.assertTrue(math.isnan(empty["estimate"]))
        self.assertTrue(math.isnan(empty["ci_low"]))
        self.assertTrue(math.isnan(empty["ci_high"]))
        metric_ci = block_bootstrap_metric_ci([], metric="rmse", n_boot=10)
        self.assertEqual(metric_ci["count"], 0)
        short = block_bootstrap_ci([1.0], [2.0], metric="mae", n_boot=20, block_length=10)
        self.assertEqual(short["block_length"], 1)
        self.assertAlmostEqual(short["estimate"], 1.0)
        with self.assertRaises(ValueError):
            block_bootstrap_ci([1.0, 2.0], [1.0], metric="mae")
        with self.assertRaises(ValueError):
            block_bootstrap_ci([1.0], [1.0], metric="log")
        with self.assertRaises(ValueError):
            block_bootstrap_ci([1.0], [1.0], n_boot=0)
        with self.assertRaises(ValueError):
            block_bootstrap_ci([1.0], [1.0], block_length=0)
        with self.assertRaises(ValueError):
            block_bootstrap_ci([1.0], [1.0], confidence=1.0)


class DieboldMarianoTests(unittest.TestCase):
    def test_dm_symmetry_and_sign_convention(self):
        rng = np.random.default_rng(3)
        actual = np.linspace(1.0, 2.0, 120)
        forecast_a = actual + rng.normal(0.0, 0.1, size=120)
        forecast_b = actual + rng.normal(0.0, 0.4, size=120)
        forward = diebold_mariano_test(forecast_a, forecast_b, actual, loss="squared")
        reverse = diebold_mariano_test(forecast_b, forecast_a, actual, loss="squared")
        self.assertFalse(forward["degenerate"])
        self.assertEqual(forward["count"], 120)
        self.assertEqual(forward["hac_lag"], int(math.floor(4.0 * (120 / 100.0) ** (2.0 / 9.0))))
        self.assertAlmostEqual(forward["statistic"], -reverse["statistic"])
        self.assertAlmostEqual(forward["p_value"], reverse["p_value"])
        self.assertAlmostEqual(forward["mean_loss_diff"], -reverse["mean_loss_diff"])
        self.assertEqual(forward["preferred"], "a")
        self.assertEqual(reverse["preferred"], "b")
        self.assertTrue(forward["significant"])
        self.assertAlmostEqual(forward["mean_loss_diff"], forward["mean_loss_a"] - forward["mean_loss_b"])

        absolute = diebold_mariano_test(
            forecast_a, forecast_b, actual, loss="absolute", hac_lag=2
        )
        self.assertEqual(absolute["loss"], "absolute")
        self.assertEqual(absolute["hac_lag"], 2)
        self.assertLess(absolute["statistic"], 0.0)
        self.assertTrue(absolute["significant"])

    def test_dm_degenerate_zero_difference_protection(self):
        actual = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        predicted = np.array([1.1, 2.1, 2.9, 4.2, 4.8])
        same = diebold_mariano_test(predicted, predicted, actual, loss="squared")
        self.assertTrue(same["degenerate"])
        self.assertIsNone(same["statistic"])
        self.assertIsNone(same["p_value"])
        self.assertFalse(same["significant"])
        self.assertEqual(same["preferred"], "tie")
        self.assertEqual(same["mean_loss_diff"], 0.0)
        self.assertEqual(same["long_run_variance"], 0.0)

        zero_actual = np.zeros(5)
        constant_diff = diebold_mariano_test(
            np.ones(5), np.full(5, 4.0), zero_actual, loss="absolute"
        )
        self.assertTrue(constant_diff["degenerate"])
        self.assertAlmostEqual(constant_diff["mean_loss_diff"], -3.0)
        self.assertIsNone(constant_diff["statistic"])

        short = diebold_mariano_test([1.0], [2.0], [1.0])
        self.assertTrue(short["degenerate"])
        self.assertEqual(short["count"], 1)
        all_nan = diebold_mariano_test([np.nan], [1.0], [1.0])
        self.assertTrue(all_nan["degenerate"])
        self.assertEqual(all_nan["count"], 0)

    def test_dm_small_scale_differences_are_not_degenerate(self):
        actual = np.zeros(20)
        phase = np.arange(20, dtype=float)
        forecast_a = 0.001 + 1e-4 * np.sin(phase)
        forecast_b = 0.001 + 1e-4 * np.cos(phase)
        result = diebold_mariano_test(
            forecast_a,
            forecast_b,
            actual,
            loss="squared",
            hac_lag=0,
        )
        self.assertFalse(result["degenerate"])
        self.assertIsNotNone(result["statistic"])
        self.assertTrue(math.isfinite(result["statistic"]))
        self.assertLess(result["long_run_variance"], 1e-12)

    def test_dm_hac_variance_and_validation(self):
        autocorrelated = np.array([1.0, 1.0, -1.0, -1.0] * 20)
        lag0 = newey_west_long_run_variance(autocorrelated, lag=0)
        lag3 = newey_west_long_run_variance(autocorrelated, lag=3)
        self.assertNotAlmostEqual(lag0, lag3)
        self.assertAlmostEqual(
            lag0, float(np.var(autocorrelated)) * len(autocorrelated) / len(autocorrelated)
        )
        self.assertEqual(newey_west_long_run_variance([2.0, 2.0, 2.0], lag=2), 0.0)

        actual = np.arange(1.0, 51.0)
        candidate = actual + 0.3 * np.sin(np.arange(50) / 2.0)
        reference = actual + 1.0
        dm_lag0 = diebold_mariano_test(
            candidate, reference, actual, loss="squared", hac_lag=0
        )
        dm_lag4 = diebold_mariano_test(
            candidate, reference, actual, loss="squared", hac_lag=4
        )
        self.assertEqual(dm_lag0["hac_lag"], 0)
        self.assertEqual(dm_lag4["hac_lag"], 4)
        self.assertFalse(dm_lag0["degenerate"])
        self.assertFalse(dm_lag4["degenerate"])
        self.assertTrue(math.isfinite(dm_lag0["statistic"]))
        self.assertTrue(math.isfinite(dm_lag4["statistic"]))
        self.assertEqual(dm_lag0["preferred"], "a")
        self.assertNotAlmostEqual(
            dm_lag0["long_run_variance"], dm_lag4["long_run_variance"]
        )

        with self.assertRaises(ValueError):
            diebold_mariano_test([1.0], [1.0, 2.0], [1.0])
        with self.assertRaises(ValueError):
            diebold_mariano_test([1.0], [1.0], [1.0], loss="huber")
        with self.assertRaises(ValueError):
            diebold_mariano_test([1.0], [1.0], [1.0], hac_lag=-1)
        with self.assertRaises(ValueError):
            newey_west_long_run_variance([1.0, 2.0], lag=-1)
        with self.assertRaises(ValueError):
            diebold_mariano_test([1.0], [1.0], [1.0], significance=1.5)


class WalkForwardBenchmarkTests(unittest.TestCase):
    def test_run_walk_forward_benchmark_structure_and_leakage(self):
        frame = benchmark.generate_benchmark_demo_data(hours=240, seed=5)
        thresholds = {
            "Wave_Height_Significant": {"warning": 2.5, "danger": 4.0},
            "Wind_Speed": {"warning": 10.0, "danger": 17.0},
        }
        model_params = {
            "persistence": {},
            "moving_average": {"window": 6},
            "exp_smoothing": {"alpha": 0.3},
            "linear_trend": {"trend_window": 12},
        }
        output = benchmark.run_walk_forward_benchmark(
            frame=frame,
            targets=["Wave_Height_Significant"],
            horizons=[1, 6],
            models=["persistence", "moving_average", "exp_smoothing", "linear_trend"],
            thresholds_map=thresholds,
            model_params=model_params,
            source_description="demo-test",
            n_splits=3,
            mode="expanding",
            base_gap=1,
            bootstrap_samples=40,
            block_length=12,
            confidence=0.95,
            bootstrap_seed=11,
        )
        self.assertTrue(output["metadata"]["leakage_check_passed"])
        self.assertEqual(output["metadata"]["base_gap"], 1)
        self.assertEqual(output["metadata"]["gap_rule"], "effective_gap = base_gap + horizon_hours")
        self.assertEqual(len(output["results"]), 1 * 2 * 4)

        for split_info in output["metadata"]["splits_by_horizon"]:
            horizon = split_info["horizon_hours"]
            self.assertEqual(split_info["gap"], 1 + horizon)
            self.assertEqual(split_info["n_splits"], 3)
            for fold in split_info["folds"]:
                self.assertTrue(fold["leakage_check_passed"])
                self.assertLessEqual(
                    fold["train_end_index"],
                    fold["test_start_index"] - split_info["gap"],
                )
                self.assertLess(
                    fold["train_last_label_index"],
                    fold["test_target_start_index"],
                )
                if fold["train_last_label_time"] is not None:
                    self.assertLess(
                        pd.Timestamp(fold["train_last_label_time"]),
                        pd.Timestamp(fold["test_start_time"]),
                    )

        for row in output["results"]:
            horizon = row["horizon_hours"]
            self.assertEqual(row["gap"], 1 + horizon)
            self.assertEqual(row["fold_count"], 3)
            self.assertEqual(len(row["folds"]), 3)
            self.assertEqual(
                row["pooled"]["count"],
                sum(fold["metrics"]["count"] for fold in row["folds"]),
            )
            for metric in ("mae", "rmse", "bias", "pearson_r"):
                self.assertIn(metric, row["fold_summary"])
                self.assertIn("mean", row["fold_summary"][metric])
            for metric in ("mae", "rmse"):
                ci = row["bootstrap_ci_95"][metric]
                self.assertEqual(ci["metric"], metric)
                self.assertEqual(ci["seed"], 11)
                self.assertEqual(ci["confidence"], 0.95)
                self.assertLessEqual(ci["ci_low"], ci["ci_high"])
            dm_block = row["dm_vs_persistence"]
            for loss in ("squared", "absolute"):
                self.assertIn(loss, dm_block)
                self.assertIn("statistic", dm_block[loss])
                self.assertIn("p_value", dm_block[loss])
                self.assertIn("degenerate", dm_block[loss])
                self.assertIn("preferred_forecast", dm_block[loss])
            if row["model"] == "persistence":
                self.assertTrue(dm_block["squared"]["degenerate"])
                self.assertIsNone(dm_block["squared"]["statistic"])
                self.assertIsNone(dm_block["squared"]["preferred_forecast"])
            else:
                self.assertFalse(dm_block["squared"]["degenerate"])
                self.assertIsNotNone(dm_block["squared"]["statistic"])

    def test_run_walk_forward_rolling_mode(self):
        frame = benchmark.generate_benchmark_demo_data(hours=180, seed=9)
        output = benchmark.run_walk_forward_benchmark(
            frame=frame,
            targets=["Wind_Speed"],
            horizons=[1],
            models=["persistence", "moving_average"],
            thresholds_map={"Wind_Speed": {"warning": 10.0, "danger": 17.0}},
            model_params={"persistence": {}, "moving_average": {"window": 4}},
            source_description="demo-rolling",
            n_splits=3,
            mode="rolling",
            train_window=24,
            bootstrap_samples=20,
            block_length=8,
            bootstrap_seed=3,
        )
        self.assertEqual(output["metadata"]["mode"], "rolling")
        for row in output["results"]:
            for fold in row["folds"]:
                self.assertEqual(fold["train_size"], 24)
                self.assertEqual(fold["train_end_index"] - fold["train_start_index"], 24)
                self.assertLess(fold["train_end_index"], fold["test_start_index"])

    def test_run_walk_forward_rolling_initializes_state_per_fold(self):
        hours = 180
        values = np.full(hours, 5.0, dtype=float)
        values[:22] = 100.0
        frame = pd.DataFrame({
            "time": pd.date_range("2024-01-01", periods=hours, freq="h"),
            "Wind_Speed": values,
        })
        output = benchmark.run_walk_forward_benchmark(
            frame=frame,
            targets=["Wind_Speed"],
            horizons=[1],
            models=["exp_smoothing"],
            thresholds_map={"Wind_Speed": {"warning": 10.0, "danger": 17.0}},
            model_params={"exp_smoothing": {"alpha": 0.05}},
            source_description="rolling-state-test",
            n_splits=3,
            mode="rolling",
            train_window=24,
            bootstrap_samples=20,
            block_length=8,
            bootstrap_seed=5,
        )
        row = output["results"][0]
        self.assertEqual(row["fold_count"], 3)
        global_predictions = benchmark.predict_model(
            "exp_smoothing", values, 1, {"alpha": 0.05}
        )
        differs_from_global = False
        for fold in row["folds"]:
            start = fold["train_start_index"]
            test_start = fold["test_start_index"]
            test_end = fold["test_end_index"]
            fold_series = values[start:test_end]
            fold_predictions = benchmark.predict_model(
                "exp_smoothing", fold_series, 1, {"alpha": 0.05}
            )
            offset = test_start - start
            expected_predictions = fold_predictions[offset : offset + (test_end - test_start)]
            expected_actual = values[test_start + 1 : test_end + 1]
            expected = benchmark._regression_metrics_block(
                expected_predictions, expected_actual
            )
            self.assertAlmostEqual(fold["metrics"]["mae"], expected["mae"], places=5)
            self.assertAlmostEqual(fold["metrics"]["rmse"], expected["rmse"], places=5)
            global_slice = global_predictions[test_start:test_end]
            if not np.allclose(expected_predictions, global_slice):
                differs_from_global = True
        self.assertTrue(differs_from_global)

    def test_walk_forward_markdown_uses_configured_confidence_label(self):
        frame = benchmark.generate_benchmark_demo_data(hours=120, seed=4)
        output = benchmark.run_walk_forward_benchmark(
            frame=frame,
            targets=["Wind_Speed"],
            horizons=[1],
            models=["persistence"],
            thresholds_map={"Wind_Speed": {"warning": 10.0, "danger": 17.0}},
            model_params={"persistence": {}},
            source_description="confidence-label-test",
            n_splits=2,
            bootstrap_samples=10,
            block_length=6,
            confidence=0.8,
            bootstrap_seed=7,
        )
        report = "\n".join(benchmark._build_walk_forward_markdown(output))
        self.assertIn("80% 區塊自助法信賴區間", report)
        self.assertIn("MAE 80% CI", report)
        self.assertIn("RMSE 80% CI", report)
        self.assertNotIn("95% CI", report)
        self.assertNotIn("95% 區塊", report)

    def test_walk_forward_requires_enough_samples(self):
        frame = benchmark.generate_benchmark_demo_data(hours=24, seed=1)
        with self.assertRaises(ValueError):
            benchmark.run_walk_forward_benchmark(
                frame=frame,
                targets=["Wind_Speed"],
                horizons=[12],
                models=["persistence"],
                thresholds_map={"Wind_Speed": {"warning": 10.0, "danger": 17.0}},
                model_params={"persistence": {}},
                source_description="too-short",
                n_splits=5,
            )


class WalkForwardCliTests(unittest.TestCase):
    def _run(self, *args):
        result = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), *args],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return result

    def test_cli_walk_forward_is_deterministic_and_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            first_dir = os.path.join(tmp, "first")
            second_dir = os.path.join(tmp, "second")
            for output in (first_dir, second_dir):
                self._run(
                    "--hours", "120",
                    "--walk-forward",
                    "--walk-forward-splits", "3",
                    "--walk-forward-gap", "2",
                    "--bootstrap-samples", "50",
                    "--bootstrap-block-length", "12",
                    "--bootstrap-seed", "17",
                    "--output", output,
                )
            first_json = Path(first_dir, "backtest_results.json").read_bytes()
            second_json = Path(second_dir, "backtest_results.json").read_bytes()
            first_md = Path(first_dir, "backtest_report.md").read_bytes()
            second_md = Path(second_dir, "backtest_report.md").read_bytes()
            self.assertEqual(first_json, second_json)
            self.assertEqual(first_md, second_md)

            results = json.loads(first_json.decode("utf-8"))
            self.assertIn("walk_forward", results)
            wf = results["walk_forward"]
            self.assertTrue(wf["metadata"]["enabled"])
            self.assertTrue(wf["metadata"]["leakage_check_passed"])
            self.assertEqual(wf["metadata"]["walk_forward_splits"], 3)
            self.assertEqual(wf["metadata"]["base_gap"], 2)
            self.assertEqual(wf["metadata"]["bootstrap"]["seed"], 17)
            self.assertEqual(len(wf["results"]), 2 * 4 * 4)
            self.assertEqual(len(wf["metadata"]["splits_by_horizon"]), 4)

            for row in wf["results"]:
                self.assertEqual(row["fold_count"], 3)
                self.assertIn("bootstrap_ci_95", row)
                self.assertIn("dm_vs_persistence", row)
                self.assertIn("squared", row["dm_vs_persistence"])
                self.assertIn("absolute", row["dm_vs_persistence"])
                for fold in row["folds"]:
                    self.assertLessEqual(
                        fold["train_end_index"],
                        fold["test_start_index"] - row["gap"],
                    )
                    self.assertLess(
                        fold["train_end_index"] - 1 + row["horizon_hours"],
                        fold["test_start_index"] + row["horizon_hours"],
                    )
                    self.assertLess(
                        pd.Timestamp(fold["train_last_label_time"]),
                        pd.Timestamp(fold["test_start_time"]),
                    )

            report = first_md.decode("utf-8")
            self.assertIn("Walk-Forward 滾動時序驗證（無資料洩漏）", report)
            self.assertIn("資料洩漏檢查：通過", report)
            self.assertIn("區塊自助法", report)
            self.assertIn("95% CI", report)
            self.assertIn("Diebold-Mariano", report)
            self.assertIn("Newey-West", report)
            self.assertIn("無法判定（零差異退化）", report)

    def test_cli_walk_forward_confidence_is_reflected_in_markdown(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = os.path.join(tmp, "confidence")
            self._run(
                "--hours", "120",
                "--walk-forward",
                "--walk-forward-splits", "2",
                "--bootstrap-samples", "20",
                "--bootstrap-block-length", "12",
                "--confidence", "0.8",
                "--output", output,
            )
            report = Path(output, "backtest_report.md").read_text(encoding="utf-8")
            self.assertIn("80% 區塊自助法信賴區間", report)
            self.assertIn("MAE 80% CI", report)
            self.assertIn("RMSE 80% CI", report)
            self.assertNotIn("95% CI", report)
            self.assertNotIn("95% 區塊", report)

    def test_cli_walk_forward_rolling_and_invalid_options(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = os.path.join(tmp, "rolling")
            self._run(
                "--hours", "240",
                "--walk-forward",
                "--walk-forward-mode", "rolling",
                "--walk-forward-window", "20",
                "--bootstrap-samples", "20",
                "--output", output,
            )
            results = json.loads(
                Path(output, "backtest_results.json").read_text(encoding="utf-8")
            )
            self.assertEqual(results["walk_forward"]["metadata"]["mode"], "rolling")
            self.assertEqual(results["walk_forward"]["metadata"]["rolling_window"], 20)
            for row in results["walk_forward"]["results"]:
                for fold in row["folds"]:
                    self.assertEqual(fold["train_size"], 20)

        bad = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "--walk-forward", "--walk-forward-gap", "-1", "--output", tempfile.gettempdir()],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(bad.returncode, 0)


if __name__ == "__main__":
    unittest.main()
