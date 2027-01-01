import math
import unittest

import numpy as np
import pandas as pd

from utils.core import (
    MISSING_SENTINELS,
    PHYSICAL_BOUNDS,
    RISK_DANGER,
    RISK_SAFE,
    RISK_UNKNOWN,
    RISK_WARNING,
    analyze_data_quality,
    build_windrose_data,
    clean_numeric_series,
    compute_error_metrics,
    create_sequences,
    evaluate_forecast_by_horizon,
    evaluate_navigability,
    evaluate_risk,
    generate_demo_buoy_data,
    parse_datetime_values,
    persistence_backtest,
    resolve_risk_thresholds,
    safe_correlation,
    split_train_validation,
    to_naive_local,
)


class NumericCleaningTests(unittest.TestCase):
    def test_sentinels_and_non_finite_become_nan(self):
        series = pd.Series([1.0, -99, -999, -9999, 9999, np.inf, -np.inf, np.nan, 2.5])
        cleaned = clean_numeric_series(series)
        self.assertEqual(cleaned.notna().sum(), 2)
        self.assertAlmostEqual(cleaned.iloc[0], 1.0)
        self.assertAlmostEqual(cleaned.iloc[8], 2.5)

    def test_physical_bounds_filter_extremes_but_keep_plausible_values(self):
        wave = pd.Series([-1.0, 0.0, 15.0, 30.0, 31.0, 100.0])
        cleaned = clean_numeric_series(wave, param="Wave_Height_Significant")
        expected = [np.nan, 0.0, 15.0, 30.0, np.nan, np.nan]
        for actual, wanted in zip(cleaned, expected):
            if math.isnan(wanted):
                self.assertTrue(math.isnan(actual))
            else:
                self.assertAlmostEqual(actual, wanted)

    def test_non_numeric_strings_become_nan(self):
        cleaned = clean_numeric_series(pd.Series(["1.5", "abc", "", None]))
        self.assertAlmostEqual(cleaned.iloc[0], 1.5)
        self.assertEqual(cleaned.notna().sum(), 1)

    def test_sentinel_values_are_removed_from_quality_report(self):
        frame = pd.DataFrame({"Wave_Height_Significant": [1.0, 2.0, 3.0, -99.0, np.nan, 100.0]})
        report = analyze_data_quality(frame, ["Wave_Height_Significant"])["Wave_Height_Significant"]
        self.assertEqual(report["total_records"], 6)
        self.assertEqual(report["missing_count"], 2)
        self.assertEqual(report["valid_count"], 4)
        self.assertEqual(report["sentinel_count"], 1)
        self.assertEqual(report["out_of_range_count"], 1)
        self.assertEqual(report["zero_count"], 0)
        self.assertEqual(report["negative_count"], 0)
        self.assertAlmostEqual(report["missing_percentage"], 200.0 / 6.0)
        self.assertGreaterEqual(report["outlier_iqr_count"], 1)

    def test_quality_report_empty_and_non_numeric(self):
        self.assertEqual(analyze_data_quality(pd.DataFrame(), ["x"]), {})
        frame = pd.DataFrame({"label": ["a", "b"]})
        report = analyze_data_quality(frame, ["label"])
        self.assertFalse(report["label"]["is_numeric"])

    def test_bounds_cover_all_configured_keys(self):
        self.assertGreaterEqual(len(PHYSICAL_BOUNDS), 8)
        self.assertIn(-99.0, MISSING_SENTINELS)

    def test_missing_sentinels_are_parameter_specific(self):
        pressure = clean_numeric_series(
            pd.Series([999.0, 901.25, 9999.0, -99.0, np.nan]),
            param="Air_Pressure",
        )
        self.assertAlmostEqual(pressure.iloc[0], 999.0)
        self.assertAlmostEqual(pressure.iloc[1], 901.25)
        self.assertTrue(pd.isna(pressure.iloc[2]))
        self.assertTrue(pd.isna(pressure.iloc[3]))
        self.assertTrue(pd.isna(pressure.iloc[4]))

        wave = clean_numeric_series(pd.Series([999.0, 1.0]), param="Wave_Height_Significant")
        self.assertTrue(pd.isna(wave.iloc[0]))
        self.assertAlmostEqual(wave.iloc[1], 1.0)

        frame = pd.DataFrame({
            "Air_Pressure": [999.0, 1010.0, 9999.0],
            "Wave_Height_Significant": [999.0, 1.0, 2.0],
        })
        quality = analyze_data_quality(frame)
        self.assertEqual(quality["Air_Pressure"]["missing_count"], 1)
        self.assertEqual(quality["Air_Pressure"]["valid_count"], 2)
        self.assertEqual(quality["Air_Pressure"]["sentinel_count"], 1)
        self.assertEqual(quality["Wave_Height_Significant"]["sentinel_count"], 1)


class TimeParsingTests(unittest.TestCase):
    def test_naive_strings_parse(self):
        parsed = parse_datetime_values(["2024-01-01 00:00:00", "2024-01-01 01:00:00"])
        self.assertEqual(parsed.iloc[0], pd.Timestamp("2024-01-01 00:00:00"))
        self.assertEqual(parsed.iloc[1], pd.Timestamp("2024-01-01 01:00:00"))

    def test_mixed_time_formats_are_all_parsed(self):
        parsed = parse_datetime_values(
            pd.Series(["2025-01-01 00:00:00", "2025/01/01 01:00:00", None])
        )
        self.assertEqual(parsed.iloc[0], pd.Timestamp("2025-01-01 00:00:00"))
        self.assertEqual(parsed.iloc[1], pd.Timestamp("2025-01-01 01:00:00"))
        self.assertTrue(pd.isna(parsed.iloc[2]))

    def test_timezone_aware_converts_to_local_naive(self):
        parsed = parse_datetime_values(
            pd.Series(["2024-01-01T00:00:00+08:00", "2024-01-01T01:00:00+08:00"])
        )
        self.assertIsNone(parsed.dt.tz)
        self.assertEqual(parsed.iloc[0], pd.Timestamp("2024-01-01 00:00:00"))
        index = to_naive_local(pd.DatetimeIndex(["2024-01-01 00:00:00+08:00"]))
        self.assertEqual(index[0], pd.Timestamp("2024-01-01 00:00:00"))

    def test_mixed_naive_and_aware_keep_local_wall_time(self):
        parsed = parse_datetime_values(
            pd.Series([
                "2025-01-01 00:00:00",
                "2025-01-01T01:00:00+08:00",
                "2024-12-31T16:00:00Z",
                "2025/01/01T02:00:00+08:00",
                "not-a-date",
            ])
        )
        self.assertIsNone(parsed.dt.tz)
        self.assertEqual(parsed.iloc[0], pd.Timestamp("2025-01-01 00:00:00"))
        self.assertEqual(parsed.iloc[1], pd.Timestamp("2025-01-01 01:00:00"))
        self.assertEqual(parsed.iloc[2], pd.Timestamp("2025-01-01 00:00:00"))
        self.assertEqual(parsed.iloc[3], pd.Timestamp("2025-01-01 02:00:00"))
        self.assertTrue(pd.isna(parsed.iloc[4]))

    def test_invalid_dates_become_nat(self):
        parsed = parse_datetime_values(["not-a-date", "2024-01-01"])
        self.assertTrue(pd.isna(parsed.iloc[0]))
        self.assertEqual(parsed.iloc[1], pd.Timestamp("2024-01-01"))


class WindroseTests(unittest.TestCase):
    def test_directions_map_to_correct_sectors_and_wrap_at_360(self):
        frame = pd.DataFrame({
            "Wind_Speed": [5.0, 5.0, 5.0, 5.0, 5.0],
            "Wind_Direction": [0.0, 350.0, 90.0, 180.0, 270.0],
        })
        rose = build_windrose_data(frame)
        totals = rose.groupby("direction_bin", observed=True)["frequency"].sum()
        self.assertEqual(int(totals["N"]), 2)
        self.assertEqual(int(totals["E"]), 1)
        self.assertEqual(int(totals["S"]), 1)
        self.assertEqual(int(totals["W"]), 1)
        self.assertAlmostEqual(totals.sum(), 5)
        self.assertAlmostEqual(rose["percentage"].sum(), 100.0, places=6)

    def test_invalid_wind_data_returns_none(self):
        self.assertIsNone(build_windrose_data(pd.DataFrame()))
        self.assertIsNone(build_windrose_data(pd.DataFrame({"Wind_Speed": [5.0]})))
        all_bad = pd.DataFrame({"Wind_Speed": [-99.0], "Wind_Direction": [-999.0]})
        self.assertIsNone(build_windrose_data(all_bad))

    def test_missing_direction_is_not_treated_as_north(self):
        frame = pd.DataFrame({
            "Wind_Speed": [5.0, 5.0, 5.0],
            "Wind_Direction": [0.0, np.nan, 360.0],
        })
        rose = build_windrose_data(frame)
        totals = rose.groupby("direction_bin", observed=True)["frequency"].sum()
        self.assertEqual(int(totals.sum()), 2)
        self.assertEqual(int(totals["N"]), 2)
        self.assertAlmostEqual(rose["percentage"].sum(), 100.0, places=6)


class NavigabilityTests(unittest.TestCase):
    def test_threshold_is_strict_less_than_and_sentinels_are_dropped(self):
        frame = pd.DataFrame({
            "Wave_Height_Significant": [1.0, 3.0, 1.0, 1.0, -99.0],
            "Wind_Speed": [5.0, 5.0, 10.0, 5.0, 5.0],
        })
        # Rows: (1,5) ok, (3,5) wave boundary excluded, (1,10) wind boundary excluded,
        # (1,5) ok -> 2/4 = 50%; sentinel row dropped.
        self.assertAlmostEqual(evaluate_navigability(frame, 3.0, 10.0), 50.0)

    def test_empty_or_invalid_inputs_return_nan(self):
        self.assertTrue(math.isnan(evaluate_navigability(None, 3.0, 10.0)))
        empty = pd.DataFrame()
        self.assertTrue(math.isnan(evaluate_navigability(empty, 3.0, 10.0)))
        missing_cols = pd.DataFrame({"Wave_Height_Significant": [1.0]})
        self.assertTrue(math.isnan(evaluate_navigability(missing_cols, 3.0, 10.0)))
        frame = pd.DataFrame({"Wave_Height_Significant": [1.0], "Wind_Speed": [1.0]})
        self.assertTrue(math.isnan(evaluate_navigability(frame, -1.0, 10.0)))
        self.assertTrue(math.isnan(evaluate_navigability(frame, None, 10.0)))
        all_nan = pd.DataFrame({
            "Wave_Height_Significant": [-99.0],
            "Wind_Speed": [np.nan],
        })
        self.assertTrue(math.isnan(evaluate_navigability(all_nan, 3.0, 10.0)))


class RiskTests(unittest.TestCase):
    THRESHOLDS = {"warning": 2.5, "danger": 4.0}

    def test_boundary_values_follow_greater_or_equal_policy(self):
        self.assertEqual(evaluate_risk(2.49, self.THRESHOLDS), RISK_SAFE)
        self.assertEqual(evaluate_risk(2.5, self.THRESHOLDS), RISK_WARNING)
        self.assertEqual(evaluate_risk(3.999, self.THRESHOLDS), RISK_WARNING)
        self.assertEqual(evaluate_risk(4.0, self.THRESHOLDS), RISK_DANGER)
        self.assertEqual(evaluate_risk(10.0, self.THRESHOLDS), RISK_DANGER)

    def test_nan_inf_missing_or_malformed_is_unknown(self):
        self.assertEqual(evaluate_risk(float("nan"), self.THRESHOLDS), RISK_UNKNOWN)
        self.assertEqual(evaluate_risk(float("inf"), self.THRESHOLDS), RISK_UNKNOWN)
        self.assertEqual(evaluate_risk(None, self.THRESHOLDS), RISK_UNKNOWN)
        self.assertEqual(evaluate_risk("abc", self.THRESHOLDS), RISK_UNKNOWN)
        self.assertEqual(evaluate_risk(1.0, {}), RISK_UNKNOWN)
        self.assertEqual(evaluate_risk(1.0, None), RISK_UNKNOWN)
        self.assertEqual(evaluate_risk(1.0, {"danger": None, "warning": None}), RISK_UNKNOWN)
        self.assertEqual(evaluate_risk(1.0, {"danger": "bad"}), RISK_UNKNOWN)

    def test_partial_threshold_configuration(self):
        self.assertEqual(evaluate_risk(3.0, {"warning": 2.0}), RISK_WARNING)
        self.assertEqual(evaluate_risk(1.0, {"warning": 2.0}), RISK_SAFE)
        self.assertEqual(evaluate_risk(5.0, {"danger": 4.0}), RISK_DANGER)
        self.assertEqual(evaluate_risk(5.0, {"danger": 4.0, "warning": 2.0}), RISK_DANGER)

    def test_resolve_risk_thresholds_prefers_top_level_then_parameter_info(self):
        top = {"Wave_Height_Significant": {"warning": 2.0, "danger": 4.0}}
        info = {"Wave_Height_Significant": {"risk_thresholds": {"warning": 9.0}}}
        self.assertEqual(
            resolve_risk_thresholds("Wave_Height_Significant", top, info),
            {"warning": 2.0, "danger": 4.0},
        )
        self.assertEqual(
            resolve_risk_thresholds("Wave_Height_Significant", {}, info),
            {"warning": 9.0},
        )
        self.assertEqual(resolve_risk_thresholds("unknown", top, info), {})
        self.assertEqual(resolve_risk_thresholds("x", None, None), {})


class SequenceTests(unittest.TestCase):
    def test_create_sequences_shapes_and_values(self):
        X, y = create_sequences(np.arange(6, dtype=float), 2)
        self.assertEqual(X.shape, (4, 2, 1))
        self.assertEqual(y.shape, (4,))
        np.testing.assert_array_equal(X[0, :, 0], [0.0, 1.0])
        np.testing.assert_array_equal(y, [2.0, 3.0, 4.0, 5.0])

        X2, y2 = create_sequences(np.arange(12, dtype=float).reshape(6, 2), 2)
        self.assertEqual(X2.shape, (4, 2, 2))
        np.testing.assert_array_equal(y2, [4.0, 6.0, 8.0, 10.0])

    def test_create_sequences_short_or_invalid_input(self):
        X, y = create_sequences(np.arange(3, dtype=float), 3)
        self.assertEqual(X.shape, (0, 3, 1))
        self.assertEqual(y.shape, (0,))
        with self.assertRaises(ValueError):
            create_sequences(np.arange(3), 0)
        with self.assertRaises(ValueError):
            create_sequences(np.zeros((2, 2, 2)), 1)

    def test_split_train_validation_clamps_to_non_empty(self):
        X = np.arange(4).reshape(4, 1)
        y = np.arange(4)
        X_train, y_train, X_test, y_test = split_train_validation(X, y, 0.0)
        self.assertEqual(len(X_train), 3)
        self.assertEqual(len(X_test), 1)
        X_train, y_train, X_test, y_test = split_train_validation(X, y, 0.5)
        self.assertEqual(len(X_train), 2)
        self.assertEqual(len(X_test), 2)
        with self.assertRaises(ValueError):
            split_train_validation(np.arange(1), np.arange(1), 0.1)
        with self.assertRaises(ValueError):
            split_train_validation(X, y, 1.0)
        with self.assertRaises(ValueError):
            split_train_validation(X, y, -0.1)


class ForecastMetricsTests(unittest.TestCase):
    def test_error_metrics_numeric_regression(self):
        metrics = compute_error_metrics([2.0, 4.0, 6.0], [1.0, 2.0, 3.0], epsilon=0.5)
        self.assertEqual(metrics["count"], 3)
        self.assertAlmostEqual(metrics["mae"], 2.0)
        self.assertAlmostEqual(metrics["rmse"], math.sqrt(14.0 / 3.0))
        self.assertAlmostEqual(metrics["bias"], 2.0)
        self.assertAlmostEqual(metrics["correlation"], 1.0)
        self.assertAlmostEqual(metrics["hit_rate"], 0.0)

    def test_error_metrics_hit_rate_and_empty(self):
        metrics = compute_error_metrics([1.0, 2.0], [1.0, 3.0], epsilon=0.0)
        self.assertAlmostEqual(metrics["hit_rate"], 0.5)
        empty = compute_error_metrics([], [], epsilon=0.1)
        self.assertEqual(empty["count"], 0)
        self.assertTrue(math.isnan(empty["mae"]))
        self.assertTrue(math.isnan(empty["hit_rate"]))
        with self.assertRaises(ValueError):
            compute_error_metrics([1.0, 2.0], [1.0])

    def test_persistence_backtest_multi_horizon(self):
        series = np.array([1.0, 2.0, 3.0, 4.0])
        results = persistence_backtest(series, horizons=(1, 3))
        self.assertEqual(results[1]["count"], 3)
        self.assertAlmostEqual(results[1]["mae"], 1.0)
        self.assertAlmostEqual(results[1]["bias"], -1.0)
        self.assertEqual(results[3]["count"], 1)
        self.assertAlmostEqual(results[3]["mae"], 3.0)

    def test_forecast_by_horizon_and_missing_observations(self):
        results = evaluate_forecast_by_horizon(
            {1: [1.0, 2.0], 3: [3.0]},
            {1: [1.0, 3.0], 3: [3.0]},
        )
        self.assertAlmostEqual(results[1]["mae"], 0.5)
        self.assertAlmostEqual(results[3]["rmse"], 0.0)
        with self.assertRaises(ValueError):
            evaluate_forecast_by_horizon({1: [1.0]}, {})
        with self.assertRaises(ValueError):
            persistence_backtest([1.0, 2.0], horizons=(0,))

    def test_safe_correlation_edge_cases(self):
        self.assertTrue(math.isnan(safe_correlation([], [])))
        self.assertTrue(math.isnan(safe_correlation([1.0], [1.0])))
        self.assertTrue(math.isnan(safe_correlation([1.0, 1.0], [1.0, 2.0])))
        self.assertAlmostEqual(safe_correlation([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]), 1.0)
        self.assertAlmostEqual(safe_correlation([1.0, 2.0], [2.0, 1.0]), -1.0)


class DemoDataTests(unittest.TestCase):
    def test_demo_data_is_deterministic_and_physical(self):
        first = generate_demo_buoy_data(hours=48, seed=7)
        second = generate_demo_buoy_data(hours=48, seed=7)
        other = generate_demo_buoy_data(hours=48, seed=8)
        pd.testing.assert_frame_equal(first, second)
        self.assertEqual(len(first), 48)
        for column in ("time", "Wave_Height_Significant", "Wind_Speed"):
            self.assertIn(column, first.columns)
        self.assertTrue((first["Wave_Height_Significant"] >= 0).all())
        self.assertTrue((first["Wind_Speed"] >= 0).all())
        self.assertTrue(first["Air_Pressure"].between(800, 1100).all())
        self.assertFalse(first.equals(other))
        self.assertTrue(first["time"].is_monotonic_increasing)

    def test_demo_data_invalid_length(self):
        with self.assertRaises(ValueError):
            generate_demo_buoy_data(hours=0)


if __name__ == "__main__":
    unittest.main()
