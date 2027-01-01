"""Pure data-processing, risk and forecast-evaluation helpers.

This module intentionally depends only on numpy/pandas so that core numeric
logic can be unit-tested without Streamlit or optional plotting libraries.
"""

import math
import warnings
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

MISSING_SENTINELS = (-99.0, -999.0, -9999.0, 999.0, 9999.0)
DIRECTION_PARAMS = frozenset({
    "Wind_Direction",
    "Wave_Main_Direction",
    "Current_Direction",
})

PHYSICAL_BOUNDS = {
    "Wave_Height_Significant": (0.0, 30.0),
    "Wave_Mean_Period": (0.0, 60.0),
    "Wave_Peak_Period": (0.0, 60.0),
    "Wave_Main_Direction": (0.0, 360.0),
    "Wind_Speed": (0.0, 120.0),
    "Wind_Gust_Speed": (0.0, 150.0),
    "Wind_Direction": (0.0, 360.0),
    "Current_Speed": (0.0, 20.0),
    "Current_Direction": (0.0, 360.0),
    "Air_Pressure": (800.0, 1100.0),
    "Air_Temperature": (-30.0, 60.0),
    "Sea_Temperature": (-5.0, 45.0),
    "Tide_Height": (-15.0, 25.0),
}

LOCAL_TIMEZONE = "Asia/Taipei"

RISK_SAFE = "安全"
RISK_WARNING = "警告"
RISK_DANGER = "危險"
RISK_UNKNOWN = "未知"

GRAVITY = 9.81
WAVE_STEEPNESS_MAX = 0.1
DEFAULT_FROZEN_MIN_RUN = 6
DEFAULT_EXPECTED_FREQ = "1h"

SPIKE_THRESHOLDS = {
    "Wave_Height_Significant": 2.5,
    "Wave_Mean_Period": 8.0,
    "Wave_Peak_Period": 8.0,
    "Wave_Main_Direction": 90.0,
    "Wind_Speed": 15.0,
    "Wind_Gust_Speed": 20.0,
    "Wind_Direction": 90.0,
    "Current_Speed": 2.0,
    "Current_Direction": 90.0,
    "Air_Pressure": 10.0,
    "Air_Temperature": 10.0,
    "Sea_Temperature": 6.0,
    "Tide_Height": 5.0,
}


def get_missing_sentinels(param: Optional[str] = None) -> tuple:
    """Return missing-value sentinels valid for a specific parameter."""
    values = tuple(float(v) for v in MISSING_SENTINELS)
    if param is None:
        return values
    bounds = PHYSICAL_BOUNDS.get(param)
    if bounds is None:
        return values
    lower, upper = bounds
    return tuple(v for v in values if not (lower <= v <= upper))


def clean_numeric_series(
    series: pd.Series,
    param: Optional[str] = None,
    sentinels: Optional[Sequence[float]] = None,
    bounds: Optional[Sequence[float]] = None,
) -> pd.Series:
    """Coerce a series to numeric and convert missing/implausible values to NaN."""
    cleaned = pd.to_numeric(pd.Series(series), errors="coerce").astype(float)
    if sentinels is None:
        sentinels = get_missing_sentinels(param)
    if sentinels:
        cleaned = cleaned.mask(cleaned.isin([float(v) for v in sentinels]))
    cleaned = cleaned.mask(~np.isfinite(cleaned))
    if bounds is None and param is not None:
        bounds = PHYSICAL_BOUNDS.get(param)
    if bounds is not None:
        lower, upper = bounds
        cleaned = cleaned.mask((cleaned < lower) | (cleaned > upper))
    return cleaned


def parse_datetime_values(values, errors: str = "coerce") -> pd.Series:
    """Parse dates robustly, including mixed formats and timezone offsets."""
    series = pd.Series(values)
    if series.empty:
        return pd.Series(pd.to_datetime(series, errors=errors))

    non_empty = series.notna()
    if series.dtype == object or pd.api.types.is_string_dtype(series):
        non_empty = non_empty & series.astype(str).str.strip().ne("")

    def _parse_mixed():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            return pd.to_datetime(series, errors=errors, format="mixed")

    def _parse_local_components():
        timestamps = []
        for value in series:
            if pd.isna(value) or (isinstance(value, str) and not value.strip()):
                timestamps.append(pd.NaT)
                continue
            try:
                timestamp = pd.Timestamp(value)
            except (ValueError, TypeError):
                if errors == "raise":
                    raise
                timestamp = pd.NaT
            if pd.isna(timestamp):
                timestamps.append(pd.NaT)
            elif timestamp.tzinfo is not None:
                timestamps.append(timestamp.tz_convert(LOCAL_TIMEZONE))
            else:
                timestamps.append(timestamp.tz_localize(LOCAL_TIMEZONE))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            parsed_local = pd.Series(pd.to_datetime(timestamps), index=series.index)
        if isinstance(parsed_local.dtype, pd.DatetimeTZDtype):
            parsed_local = (
                parsed_local.dt.tz_convert(LOCAL_TIMEZONE).dt.tz_localize(None)
            )
        return parsed_local

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            parsed = pd.to_datetime(series, errors=errors)
    except (ValueError, TypeError):
        try:
            parsed = _parse_mixed()
        except (ValueError, TypeError):
            return _parse_local_components()

    if (non_empty & parsed.isna()).any():
        try:
            parsed = _parse_mixed()
        except (ValueError, TypeError):
            return _parse_local_components()
        if (non_empty & parsed.isna()).any():
            return _parse_local_components()

    if isinstance(parsed.dtype, pd.DatetimeTZDtype):
        return parsed.dt.tz_convert(LOCAL_TIMEZONE).dt.tz_localize(None)
    if not pd.api.types.is_datetime64_any_dtype(parsed):
        return _parse_local_components()
    return parsed


def to_naive_local(values, tz: str = LOCAL_TIMEZONE):
    """Convert a Series or DatetimeIndex to timezone-naive local wall time."""
    if isinstance(values, pd.DatetimeIndex):
        index = values
        if index.tz is not None:
            index = index.tz_convert(tz).tz_localize(None)
        return index
    series = pd.Series(values)
    parsed = pd.to_datetime(series, errors="coerce")
    if getattr(parsed.dt, "tz", None) is not None:
        parsed = parsed.dt.tz_convert(tz).dt.tz_localize(None)
    return parsed


def analyze_data_quality(df: pd.DataFrame, relevant_params: Optional[Iterable[str]] = None) -> Dict:
    """Compute missing/sentinel/outlier metrics for numeric buoy parameters."""
    quality_metrics: Dict = {}
    if df is None or df.empty:
        return quality_metrics

    if relevant_params is None:
        relevant_params = [
            col for col in df.columns
            if pd.api.types.is_numeric_dtype(df[col])
        ]

    for param_col in relevant_params:
        if param_col not in df.columns:
            continue
        original = df[param_col]
        total_records = len(original)
        is_numeric = pd.api.types.is_numeric_dtype(original)
        if not is_numeric:
            quality_metrics[param_col] = {"is_numeric": False}
            continue

        numeric = pd.to_numeric(original, errors="coerce").astype(float)
        sentinels = get_missing_sentinels(param_col)
        sentinel_mask = numeric.isin([float(v) for v in sentinels])
        missing_mask = numeric.isna() | sentinel_mask
        missing_count = int(missing_mask.sum())
        valid_count = int(total_records - missing_count)
        missing_percentage = (missing_count / total_records) * 100 if total_records > 0 else 0.0

        cleaned = numeric.mask(missing_mask)
        bounds = PHYSICAL_BOUNDS.get(param_col)
        out_of_range_count = 0
        if bounds is not None and not cleaned.empty:
            lower, upper = bounds
            out_of_range_count = int(((cleaned < lower) | (cleaned > upper)).sum())
        cleaned = cleaned.mask(~np.isfinite(cleaned))

        series_clean = cleaned.dropna()
        outlier_iqr_count = 0
        if len(series_clean) > 0:
            q1, q3 = series_clean.quantile(0.25), series_clean.quantile(0.75)
            iqr = q3 - q1
            if iqr > 1e-9:
                lower_iqr, upper_iqr = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                outlier_iqr_count = int(
                    ((series_clean < lower_iqr) | (series_clean > upper_iqr)).sum()
                )

        quality_metrics[param_col] = {
            "total_records": total_records,
            "valid_count": valid_count,
            "missing_count": missing_count,
            "missing_percentage": missing_percentage,
            "zero_count": int((cleaned == 0).sum()),
            "negative_count": int((cleaned < 0).sum()),
            "sentinel_count": int(sentinel_mask.sum()),
            "out_of_range_count": out_of_range_count,
            "outlier_iqr_count": outlier_iqr_count,
            "is_numeric": True,
        }
    return quality_metrics


def compute_wave_steepness(wave_height, period) -> pd.Series:
    """Compute deep-water wave steepness H / (g T^2 / 2pi); invalid rows -> NaN."""
    wave = clean_numeric_series(wave_height, param="Wave_Height_Significant")
    period_series = clean_numeric_series(period, param="Wave_Mean_Period")
    if len(wave) != len(period_series):
        raise ValueError("wave_height and period must have the same length")
    wave_values = wave.to_numpy(dtype=float)
    period_values = period_series.to_numpy(dtype=float)
    steepness = np.full(len(wave_values), np.nan, dtype=float)
    if len(wave_values):
        valid = (
            np.isfinite(wave_values)
            & np.isfinite(period_values)
            & (period_values > 0.0)
            & (wave_values >= 0.0)
        )
        wavelength = GRAVITY * period_values[valid] ** 2 / (2.0 * math.pi)
        steepness[valid] = wave_values[valid] / wavelength
    index = wave.index if isinstance(wave, pd.Series) else pd.RangeIndex(len(steepness))
    return pd.Series(steepness, index=index, name="wave_steepness")


def detect_steepness_anomalies(
    wave_height,
    period,
    max_steepness: float = WAVE_STEEPNESS_MAX,
    min_steepness: float = 0.0,
) -> Dict:
    """Flag wave height/period combinations with implausible steepness."""
    upper = _as_finite_float(max_steepness)
    lower = _as_finite_float(min_steepness)
    if upper is None or lower is None or upper < 0.0 or lower < 0.0 or lower > upper:
        raise ValueError("steepness thresholds must be finite and satisfy 0 <= min <= max")
    steepness = compute_wave_steepness(wave_height, period).to_numpy(dtype=float)
    finite = np.isfinite(steepness)
    checked_count = int(finite.sum())
    anomaly_mask = finite & ((steepness > upper) | (steepness < lower))
    anomaly_count = int(anomaly_mask.sum())
    max_value = float(np.max(steepness[finite])) if checked_count else float("nan")
    return {
        "threshold_min": lower,
        "threshold_max": upper,
        "checked_count": checked_count,
        "anomaly_count": anomaly_count,
        "anomaly_ratio": (
            float(anomaly_count / checked_count) if checked_count else None
        ),
        "max_steepness": max_value,
        "anomaly_positions": [int(i) for i in np.where(anomaly_mask)[0]],
    }


def detect_frozen_sensor(
    series,
    min_run: int = DEFAULT_FROZEN_MIN_RUN,
    tolerance: float = 1e-9,
    param: Optional[str] = None,
) -> Dict:
    """Detect consecutive runs of identical finite values (stuck sensor)."""
    min_run = int(min_run)
    if min_run < 2:
        raise ValueError("min_run must be at least 2")
    tolerance_value = _as_finite_float(tolerance)
    if tolerance_value is None or tolerance_value < 0.0:
        raise ValueError("tolerance must be a finite non-negative number")
    values = clean_numeric_series(series, param=param).to_numpy(dtype=float)
    total = len(values)
    frozen_mask = np.zeros(total, dtype=bool)
    runs = []
    index = 0
    valid_count = 0
    while index < total:
        if not np.isfinite(values[index]):
            index += 1
            continue
        valid_count += 1
        end = index + 1
        while (
            end < total
            and np.isfinite(values[end])
            and abs(values[end] - values[index]) <= tolerance_value
        ):
            valid_count += 1
            end += 1
        length = end - index
        if length >= min_run:
            frozen_mask[index:end] = True
            runs.append({"start": int(index), "end": int(end - 1), "length": int(length)})
        index = end
    frozen_points = int(frozen_mask.sum())
    return {
        "min_run": min_run,
        "tolerance": tolerance_value,
        "valid_count": int(valid_count),
        "frozen_run_count": len(runs),
        "longest_frozen_run": max((run["length"] for run in runs), default=0),
        "frozen_points": frozen_points,
        "frozen_ratio": float(frozen_points / valid_count) if valid_count else None,
        "runs": runs,
    }


def detect_spikes(
    series,
    threshold: Optional[float] = None,
    param: Optional[str] = None,
) -> Dict:
    """Detect adjacent-step jumps larger than threshold (or param default)."""
    values = clean_numeric_series(series, param=param).to_numpy(dtype=float)
    resolved = threshold
    if resolved is None:
        resolved = SPIKE_THRESHOLDS.get(param) if param else None
    if resolved is None:
        finite_values = values[np.isfinite(values)]
        if len(finite_values) >= 2:
            median = float(np.median(finite_values))
            mad = float(np.median(np.abs(finite_values - median)))
            scale = 1.4826 * mad
            resolved = 8.0 * scale if scale > 1e-12 else 0.0
        else:
            resolved = 0.0
    threshold_value = _as_finite_float(resolved)
    if threshold_value is None or threshold_value < 0.0:
        raise ValueError("spike threshold must be a finite non-negative number")

    total = len(values)
    if total < 2:
        return {
            "threshold": threshold_value,
            "compared_count": 0,
            "spike_count": 0,
            "spike_ratio": None,
            "max_abs_jump": float("nan"),
            "spike_positions": [],
        }
    jumps = np.full(total - 1, np.nan, dtype=float)
    both_valid = np.isfinite(values[:-1]) & np.isfinite(values[1:])
    jumps[both_valid] = values[1:][both_valid] - values[:-1][both_valid]
    if param in DIRECTION_PARAMS:
        absolute_jumps = np.abs(jumps)
        jumps = np.minimum(absolute_jumps, 360.0 - absolute_jumps)
    finite_jumps = np.isfinite(jumps)
    compared_count = int(finite_jumps.sum())
    spike_mask = finite_jumps & (np.abs(jumps) > threshold_value)
    spike_count = int(spike_mask.sum())
    max_abs_jump = (
        float(np.max(np.abs(jumps[finite_jumps]))) if compared_count else float("nan")
    )
    return {
        "threshold": threshold_value,
        "compared_count": compared_count,
        "spike_count": spike_count,
        "spike_ratio": float(spike_count / compared_count) if compared_count else None,
        "max_abs_jump": max_abs_jump,
        "spike_positions": [int(i) + 1 for i in np.where(spike_mask)[0]],
    }


def summarize_missing_runs(
    series,
    min_length: int = 1,
    param: Optional[str] = None,
) -> Dict:
    """Summarise consecutive missing-value runs (NaN/sentinel/invalid)."""
    min_length = int(min_length)
    if min_length < 1:
        raise ValueError("min_length must be a positive integer")
    values = clean_numeric_series(series, param=param).to_numpy(dtype=float)
    total = len(values)
    missing_mask = ~np.isfinite(values)
    runs = []
    index = 0
    while index < total:
        if not missing_mask[index]:
            index += 1
            continue
        end = index + 1
        while end < total and missing_mask[end]:
            end += 1
        length = end - index
        if length >= min_length:
            runs.append({"start": int(index), "end": int(end - 1), "length": int(length)})
        index = end
    return {
        "total_records": int(total),
        "missing_count": int(missing_mask.sum()),
        "missing_run_count": len(runs),
        "longest_missing_run": max((run["length"] for run in runs), default=0),
        "runs": runs,
    }


def _parse_expected_step(expected_freq):
    try:
        step = pd.Timedelta(expected_freq)
    except (TypeError, ValueError):
        text = str(expected_freq).strip()
        try:
            step = pd.Timedelta("1" + text) if text and text[0].isalpha() else None
        except (TypeError, ValueError):
            step = None
    if step is None or pd.isna(step) or step <= pd.Timedelta(0):
        return None
    return step


def summarize_time_gaps(times, expected_freq: str = DEFAULT_EXPECTED_FREQ) -> Dict:
    """Summarise missing expected timestamps between consecutive observations."""
    step = _parse_expected_step(expected_freq)
    if step is None:
        raise ValueError("expected_freq must be a valid positive pandas frequency")
    try:
        parsed = parse_datetime_values(pd.Series(times))
    except (TypeError, ValueError):
        parsed = pd.Series(pd.to_datetime(pd.Series(times), errors="coerce"))
    valid_times = parsed.dropna().drop_duplicates().sort_values().reset_index(drop=True)
    gaps = []
    total_missing_steps = 0
    if len(valid_times) >= 2:
        for position in range(1, len(valid_times)):
            previous = valid_times.iloc[position - 1]
            current = valid_times.iloc[position]
            delta = current - previous
            if delta > step:
                missing_steps = max(0, int(math.ceil(delta / step)) - 1)
                gaps.append({
                    "previous": str(previous),
                    "next": str(current),
                    "delta": str(delta),
                    "missing_steps": missing_steps,
                })
                total_missing_steps += missing_steps
    return {
        "expected_interval": str(step),
        "timestamp_count": int(len(valid_times)),
        "gap_count": len(gaps),
        "total_missing_steps": int(total_missing_steps),
        "max_missing_steps": max((gap["missing_steps"] for gap in gaps), default=0),
        "gaps": gaps,
    }


def compute_quality_score(
    total_records: int,
    missing_count: int = 0,
    anomaly_count: int = 0,
) -> float:
    """Compute a deterministic 0-100 quality score from missing/anomaly ratios."""
    total = max(0, int(total_records))
    if total == 0:
        return 0.0
    missing = min(total, max(0, int(missing_count)))
    anomalies = min(total, max(0, int(anomaly_count)))
    penalty = (missing + anomalies) / float(total)
    score = max(0.0, min(100.0, 100.0 * (1.0 - penalty)))
    return round(float(score), 6)


def build_anomaly_report(
    df: Optional[pd.DataFrame],
    params: Optional[Iterable[str]] = None,
    expected_freq: str = DEFAULT_EXPECTED_FREQ,
    frozen_min_run: int = DEFAULT_FROZEN_MIN_RUN,
    spike_thresholds: Optional[Dict] = None,
) -> Dict:
    """Build a deterministic data-quality/anomaly report for buoy parameters."""
    parsed_step = _parse_expected_step(expected_freq)
    empty_gaps = {
        "expected_interval": str(parsed_step) if parsed_step is not None else None,
        "timestamp_count": 0,
        "gap_count": 0,
        "total_missing_steps": 0,
        "max_missing_steps": 0,
        "gaps": [],
    }
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return {
            "rows": 0,
            "parameters": {},
            "wave_steepness": None,
            "time_gaps": empty_gaps,
            "overall_quality_score": None,
        }

    if params is None:
        relevant_params = [
            column for column in df.columns
            if pd.api.types.is_numeric_dtype(df[column])
        ]
    else:
        relevant_params = [param for param in params if param in df.columns]

    thresholds = spike_thresholds if isinstance(spike_thresholds, dict) else {}
    parameter_reports: Dict = {}
    scores = []
    for param in relevant_params:
        raw = df[param]
        total = len(raw)
        numeric = pd.to_numeric(pd.Series(raw), errors="coerce").astype(float)
        numeric = numeric.mask(numeric.isin(list(get_missing_sentinels(param))))
        numeric = numeric.mask(~np.isfinite(numeric))
        bounds = PHYSICAL_BOUNDS.get(param)
        if bounds is not None:
            lower, upper = bounds
            out_of_range_count = int(((numeric < lower) | (numeric > upper)).sum())
            numeric = numeric.mask((numeric < lower) | (numeric > upper))
        else:
            out_of_range_count = 0
        missing_mask = ~np.isfinite(numeric)
        missing_count = int(missing_mask.sum())
        valid_count = int(total - missing_count)

        missing_runs = summarize_missing_runs(numeric, param=param)
        spikes = detect_spikes(numeric, threshold=thresholds.get(param), param=param)
        frozen = detect_frozen_sensor(numeric, min_run=frozen_min_run, param=param)
        anomaly_points = spikes["spike_count"] + frozen["frozen_points"] + out_of_range_count
        quality_score = compute_quality_score(total, missing_count, anomaly_points)
        scores.append(quality_score)
        parameter_reports[param] = {
            "total_records": int(total),
            "valid_count": valid_count,
            "missing_count": missing_count,
            "missing_ratio": float(missing_count / total) if total else None,
            "out_of_range_count": out_of_range_count,
            "missing_runs": missing_runs,
            "spikes": spikes,
            "frozen_sensor": frozen,
            "quality_score": quality_score,
        }

    steepness_report = None
    if (
        "Wave_Height_Significant" in df.columns
        and "Wave_Mean_Period" in df.columns
    ):
        steepness_report = detect_steepness_anomalies(
            df["Wave_Height_Significant"], df["Wave_Mean_Period"]
        )

    if "time" in df.columns:
        time_gaps = summarize_time_gaps(df["time"], expected_freq)
    else:
        time_gaps = empty_gaps

    overall = round(float(np.mean(scores)), 6) if scores else None
    return {
        "rows": int(len(df)),
        "parameters": parameter_reports,
        "wave_steepness": steepness_report,
        "time_gaps": time_gaps,
        "overall_quality_score": overall,
    }


def evaluate_navigability(
    df: pd.DataFrame,
    wave_threshold: float,
    wind_threshold: float,
) -> float:
    """Return percentage of observations strictly below both thresholds."""
    if df is None or df.empty:
        return float("nan")
    if "Wave_Height_Significant" not in df.columns or "Wind_Speed" not in df.columns:
        return float("nan")
    try:
        wave_threshold = float(wave_threshold)
        wind_threshold = float(wind_threshold)
    except (TypeError, ValueError):
        return float("nan")
    if not (math.isfinite(wave_threshold) and math.isfinite(wind_threshold)):
        return float("nan")
    if wave_threshold <= 0 or wind_threshold <= 0:
        return float("nan")

    wave = clean_numeric_series(df["Wave_Height_Significant"])
    wind = clean_numeric_series(df["Wind_Speed"])
    valid = pd.DataFrame({"wave": wave, "wind": wind}).dropna()
    if valid.empty:
        return float("nan")
    navigable = (valid["wave"] < wave_threshold) & (valid["wind"] < wind_threshold)
    return float(navigable.sum() / len(valid) * 100.0)


def build_windrose_data(df: pd.DataFrame) -> Optional[pd.DataFrame]:
    """Build 16-sector wind-rose frequency table with correct circular bins."""
    if df is None or df.empty:
        return None
    if "Wind_Speed" not in df.columns or "Wind_Direction" not in df.columns:
        return None

    speed = clean_numeric_series(df["Wind_Speed"], param="Wind_Speed")
    direction = clean_numeric_series(df["Wind_Direction"], param="Wind_Direction")
    # Direction 360 is equivalent to 0; missing directions stay missing.
    direction = direction.mask(direction == 360.0, 0.0)
    frame = pd.DataFrame({"Wind_Speed": speed, "Wind_Direction": direction}).dropna()
    if frame.empty:
        return None

    dir_bins = list(np.arange(-11.25, 360.0, 22.5))
    dir_labels = [
        "N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
        "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW",
    ]
    speed_bins = [-1, 2, 4, 6, 8, 10, 12, np.inf]
    speed_labels = [
        "0-2 m/s", "2-4 m/s", "4-6 m/s", "6-8 m/s",
        "8-10 m/s", "10-12 m/s", ">12 m/s",
    ]

    frame["direction_bin"] = pd.cut(
        ((frame["Wind_Direction"] + 11.25) % 360.0) - 11.25,
        bins=dir_bins,
        labels=dir_labels,
        right=False,
    )
    frame["speed_bin"] = pd.cut(
        frame["Wind_Speed"], bins=speed_bins, labels=speed_labels, right=True
    )
    windrose_df = (
        frame.groupby(["direction_bin", "speed_bin"], observed=False)
        .size()
        .reset_index(name="frequency")
    )
    windrose_df["percentage"] = windrose_df["frequency"] / len(frame) * 100.0
    return windrose_df


def _as_finite_float(value) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def evaluate_risk(value, thresholds: Optional[Dict]) -> str:
    """Classify a numeric value as 安全/警告/危險/未知 using configured thresholds.

    NaN, infinities, non-numeric values, missing thresholds and malformed
    threshold dictionaries all yield 未知 instead of falsely reporting 安全.
    """
    if not isinstance(thresholds, dict) or not thresholds:
        return RISK_UNKNOWN
    numeric_value = _as_finite_float(value)
    if numeric_value is None:
        return RISK_UNKNOWN

    danger = _as_finite_float(thresholds.get("danger"))
    warning = _as_finite_float(thresholds.get("warning"))
    if danger is None and warning is None:
        return RISK_UNKNOWN
    if danger is not None and numeric_value >= danger:
        return RISK_DANGER
    if warning is not None and numeric_value >= warning:
        return RISK_WARNING
    return RISK_SAFE


def resolve_risk_thresholds(
    param_key: str,
    risk_thresholds: Optional[Dict] = None,
    parameter_info: Optional[Dict] = None,
) -> Dict:
    """Resolve thresholds from the top-level map, falling back to parameter_info."""
    if isinstance(risk_thresholds, dict):
        candidate = risk_thresholds.get(param_key)
        if isinstance(candidate, dict) and candidate:
            return candidate
    if isinstance(parameter_info, dict):
        info = parameter_info.get(param_key)
        if isinstance(info, dict):
            candidate = info.get("risk_thresholds")
            if isinstance(candidate, dict) and candidate:
                return candidate
    return {}


def create_sequences(data, look_back: int):
    """Create sliding-window sequences robustly for 1D or 2D input arrays."""
    array = np.asarray(data)
    if array.ndim == 1:
        array = array.reshape(-1, 1)
    if array.ndim != 2:
        raise ValueError("data must be a 1D or 2D array")
    if look_back is None or int(look_back) < 1:
        raise ValueError("look_back must be a positive integer")
    look_back = int(look_back)
    feature_count = array.shape[1]

    num_sequences = len(array) - look_back
    if num_sequences <= 0:
        return (
            np.empty((0, look_back, feature_count), dtype=array.dtype),
            np.empty((0,), dtype=array.dtype),
        )

    windows = np.lib.stride_tricks.sliding_window_view(array, look_back, axis=0)
    # sliding_window_view returns shape (N-look_back+1, features, look_back)
    # for axis=0 on a 2D array; reorder to (N, look_back, features).
    if windows.ndim == 3 and windows.shape[1] == feature_count and windows.shape[2] == look_back:
        X = np.transpose(windows[:num_sequences], (0, 2, 1))
    else:
        X = windows[:num_sequences]
    y = array[look_back:, 0]
    return np.array(X), np.array(y)


def split_train_validation(X, y, validation_split: float = 0.1):
    """Chronologically split sequences while keeping both splits non-empty."""
    try:
        validation_split = float(validation_split)
    except (TypeError, ValueError):
        raise ValueError("validation_split must be a number")
    if not 0.0 <= validation_split < 1.0:
        raise ValueError("validation_split must be in [0, 1)")
    if len(X) < 2 or len(y) != len(X):
        raise ValueError("At least two aligned sequences are required")
    train_size = int(len(X) * (1.0 - validation_split))
    train_size = max(1, min(train_size, len(X) - 1))
    return X[:train_size], y[:train_size], X[train_size:], y[train_size:]


def generate_walk_forward_splits(
    n_samples: int,
    n_splits: int = 5,
    test_size: Optional[int] = None,
    min_train_size: Optional[int] = None,
    gap: int = 0,
    mode: str = "expanding",
    train_window: Optional[int] = None,
    embargo: Optional[int] = None,
) -> List[Dict]:
    """Generate leakage-free walk-forward train/test index splits.

    Parameters
    ----------
    n_samples : int
        Number of ordered samples (forecast origins or observations).
    n_splits : int
        Number of sequential validation folds anchored at the end of the data.
    test_size : int, optional
        Size of each validation fold. Defaults to ``n_samples // (n_splits + 1)``.
    min_train_size : int, optional
        Minimum number of samples required in every training window (default 1).
        In rolling mode, when ``train_window`` is omitted and ``min_train_size``
        is supplied, it is also used as the fixed rolling training window size.
    gap : int, optional
        Embargo size (number of samples) between the end of training and the
        start of validation. For multi-step forecasts, set ``gap`` to at least
        the forecast horizon so that the latest training label cannot overlap
        the validation period.
    mode : {"expanding", "rolling"}
        Expanding windows always start at index 0; rolling windows keep a fixed
        ``train_window`` length.
    train_window : int, optional
        Fixed training window length for rolling mode. Defaults to the first
        fold's training length (or ``min_train_size`` when explicitly given).
    embargo : int, optional
        Alias for ``gap``. When both are supplied, the larger value is used.

    Returns
    -------
    list of dict
        Each fold contains ``fold``, ``mode``, ``gap``, ``train_start``,
        ``train_end`` (exclusive), ``test_start``, ``test_end`` (exclusive),
        ``train_size``, ``test_size``, ``train_indices`` and ``test_indices``.
        Every fold guarantees ``train_end <= test_start - gap`` and disjoint
        train/test indices with training strictly earlier than validation.
    """
    try:
        n_samples = int(n_samples)
    except (TypeError, ValueError):
        raise ValueError("n_samples must be an integer")
    if n_samples < 2:
        raise ValueError("n_samples must be at least 2")
    try:
        n_splits = int(n_splits)
    except (TypeError, ValueError):
        raise ValueError("n_splits must be an integer")
    if n_splits < 1:
        raise ValueError("n_splits must be a positive integer")
    try:
        gap = int(gap)
    except (TypeError, ValueError):
        raise ValueError("gap must be a non-negative integer")
    if gap < 0:
        raise ValueError("gap must be a non-negative integer")
    if embargo is not None:
        try:
            embargo_value = int(embargo)
        except (TypeError, ValueError):
            raise ValueError("embargo must be a non-negative integer")
        if embargo_value < 0:
            raise ValueError("embargo must be a non-negative integer")
        gap = max(gap, embargo_value)
    normalized_mode = str(mode).strip().lower()
    if normalized_mode not in ("expanding", "rolling"):
        raise ValueError("mode must be 'expanding' or 'rolling'")

    if test_size is None:
        test_size = n_samples // (n_splits + 1)
    else:
        try:
            test_size = int(test_size)
        except (TypeError, ValueError):
            raise ValueError("test_size must be a positive integer")
    if test_size < 1:
        raise ValueError("test_size must be a positive integer")

    if min_train_size is None:
        min_train = 1
        min_train_explicit = False
    else:
        try:
            min_train = int(min_train_size)
        except (TypeError, ValueError):
            raise ValueError("min_train_size must be a positive integer")
        if min_train < 1:
            raise ValueError("min_train_size must be a positive integer")
        min_train_explicit = True

    first_test_start = n_samples - n_splits * test_size
    first_train_end = first_test_start - gap
    if first_train_end < min_train:
        raise ValueError(
            "Not enough samples for walk-forward splits: need at least "
            f"min_train_size({min_train}) + gap({gap}) + n_splits({n_splits})"
            f" * test_size({test_size}) = "
            f"{min_train + gap + n_splits * test_size}, got {n_samples}"
        )

    window = None
    if normalized_mode == "rolling":
        if train_window is None:
            window = min_train if min_train_explicit else first_train_end
        else:
            try:
                window = int(train_window)
            except (TypeError, ValueError):
                raise ValueError("train_window must be a positive integer")
        if window < 1:
            raise ValueError("train_window must be a positive integer")
        if window < min_train:
            raise ValueError("train_window must be at least min_train_size")
        if first_train_end < window:
            raise ValueError(
                f"train_window({window}) exceeds the first fold training size "
                f"({first_train_end})"
            )

    folds: List[Dict] = []
    for fold_index in range(n_splits):
        test_end = n_samples - (n_splits - 1 - fold_index) * test_size
        test_start = test_end - test_size
        train_end = test_start - gap
        if train_end < min_train:
            raise ValueError(
                f"Fold {fold_index} has insufficient training samples "
                f"({train_end} < {min_train})"
            )
        if normalized_mode == "expanding":
            train_start = 0
        else:
            train_start = train_end - window
            if train_start < 0:
                raise ValueError(
                    f"Fold {fold_index} rolling window starts before index 0"
                )
        train_indices = np.arange(train_start, train_end, dtype=int)
        test_indices = np.arange(test_start, test_end, dtype=int)
        if len(train_indices) == 0 or len(test_indices) == 0:
            raise ValueError(f"Fold {fold_index} produced an empty split")
        if train_end > test_start - gap:
            raise RuntimeError("walk-forward split violates embargo constraint")
        if np.intersect1d(train_indices, test_indices).size:
            raise RuntimeError("walk-forward split has overlapping indices")
        folds.append({
            "fold": int(fold_index),
            "mode": normalized_mode,
            "gap": int(gap),
            "train_start": int(train_start),
            "train_end": int(train_end),
            "test_start": int(test_start),
            "test_end": int(test_end),
            "train_size": int(len(train_indices)),
            "test_size": int(len(test_indices)),
            "train_indices": train_indices,
            "test_indices": test_indices,
        })
    return folds


def safe_correlation(actual, predicted) -> float:
    """Pearson correlation with NaN for empty/constant/insufficient inputs."""
    x = np.asarray(actual, dtype=float).ravel()
    y = np.asarray(predicted, dtype=float).ravel()
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 2:
        return float("nan")
    x_centered = x - x.mean()
    y_centered = y - y.mean()
    denominator = math.sqrt(float(np.dot(x_centered, x_centered) * np.dot(y_centered, y_centered)))
    if denominator <= 1e-12:
        return float("nan")
    return float(np.dot(x_centered, y_centered) / denominator)


def compute_error_metrics(predicted, actual, epsilon: Optional[float] = None) -> Dict:
    """Compute MAE/RMSE/bias/correlation/hit-rate on finite paired values."""
    pred = np.asarray(predicted, dtype=float).ravel()
    obs = np.asarray(actual, dtype=float).ravel()
    if pred.shape != obs.shape:
        raise ValueError("predicted and actual must have the same number of values")
    mask = np.isfinite(pred) & np.isfinite(obs)
    pred, obs = pred[mask], obs[mask]
    count = int(len(pred))
    if count == 0:
        return {
            "count": 0,
            "mae": float("nan"),
            "rmse": float("nan"),
            "bias": float("nan"),
            "correlation": float("nan"),
            "hit_rate": float("nan") if epsilon is not None else None,
        }
    error = pred - obs
    mae = float(np.mean(np.abs(error)))
    rmse = float(np.sqrt(np.mean(error ** 2)))
    bias = float(np.mean(error))
    correlation = safe_correlation(obs, pred)
    hit_rate = None
    if epsilon is not None:
        eps = _as_finite_float(epsilon)
        if eps is not None and eps >= 0:
            hit_rate = float(np.mean(np.abs(error) <= eps))
        else:
            hit_rate = float("nan")
    return {
        "count": count,
        "mae": mae,
        "rmse": rmse,
        "bias": bias,
        "correlation": correlation,
        "hit_rate": hit_rate,
    }


def persistence_backtest(
    series,
    horizons: Sequence[int] = (1, 3, 6),
    epsilon: Optional[float] = None,
) -> Dict[int, Dict]:
    """Persistence baseline backtest grouped by forecast lead time (hours).

    For each horizon h, the prediction at time t is observation[t] and the
    target is observation[t + h].  This gives a deterministic numeric baseline
    for 1/3/6-hour sea-state forecast evaluation.
    """
    values = np.asarray(series, dtype=float).ravel()
    results: Dict[int, Dict] = {}
    for horizon in horizons:
        h = int(horizon)
        if h < 1:
            raise ValueError("horizons must be positive integers")
        if len(values) <= h:
            results[h] = compute_error_metrics(np.array([]), np.array([]), epsilon)
            continue
        origin_values = values[:-h]
        target_values = values[h:]
        results[h] = compute_error_metrics(origin_values, target_values, epsilon)
    return results


def evaluate_forecast_by_horizon(
    predictions: Dict[int, Sequence[float]],
    observations: Dict[int, Sequence[float]],
    epsilon: Optional[float] = None,
) -> Dict[int, Dict]:
    """Evaluate supplied predictions/observations for each lead-time horizon."""
    results: Dict[int, Dict] = {}
    for horizon in predictions:
        if horizon not in observations:
            raise ValueError(f"Missing observations for horizon {horizon}")
        results[int(horizon)] = compute_error_metrics(
            predictions[horizon], observations[horizon], epsilon
        )
    return results


def generate_demo_buoy_data(
    hours: int = 504,
    start: str = "2025-01-01",
    seed: int = 2026,
) -> pd.DataFrame:
    """Generate deterministic credential-free synthetic hourly buoy data."""
    hours = int(hours)
    if hours < 1:
        raise ValueError("hours must be positive")
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range(start=pd.Timestamp(start), periods=hours, freq="h")
    index = np.arange(hours, dtype=float)
    wave = (
        1.6
        + 0.50 * np.sin(2 * np.pi * index / 24.0)
        + 0.35 * np.sin(2 * np.pi * index / 91.0)
        + rng.uniform(-0.12, 0.12, size=hours)
    )
    wind = (
        6.0
        + 1.5 * np.sin(2 * np.pi * (index - 3.0) / 24.0)
        + rng.uniform(-0.5, 0.5, size=hours)
    )
    direction = (180.0 + 45.0 * np.sin(2 * np.pi * index / 48.0)) % 360.0
    pressure = 1013.0 + 3.0 * np.sin(2 * np.pi * index / 72.0)
    return pd.DataFrame(
        {
            "time": timestamps,
            "Wave_Height_Significant": np.round(np.clip(wave, 0.0, None), 3),
            "Wind_Speed": np.round(np.clip(wind, 0.0, None), 3),
            "Wind_Direction": np.round(direction, 3),
            "Air_Pressure": np.round(pressure, 3),
        }
    )
