"""Pure data-processing, risk and forecast-evaluation helpers.

This module intentionally depends only on numpy/pandas so that core numeric
logic can be unit-tested without Streamlit or optional plotting libraries.
"""

import math
import warnings
from typing import Dict, Iterable, Optional, Sequence

import numpy as np
import pandas as pd

MISSING_SENTINELS = (-99.0, -999.0, -9999.0, 999.0, 9999.0)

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


def clean_numeric_series(
    series: pd.Series,
    param: Optional[str] = None,
    sentinels: Sequence[float] = MISSING_SENTINELS,
    bounds: Optional[Sequence[float]] = None,
) -> pd.Series:
    """Coerce a series to numeric and convert missing/implausible values to NaN."""
    cleaned = pd.to_numeric(pd.Series(series), errors="coerce").astype(float)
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
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            parsed = pd.to_datetime(series, errors=errors)
    except (ValueError, TypeError):
        try:
            parsed = pd.to_datetime(series, errors=errors, format="mixed")
        except (ValueError, TypeError):
            parsed = pd.to_datetime(series, errors=errors, utc=True)
    if isinstance(parsed.dtype, pd.DatetimeTZDtype):
        parsed = parsed.dt.tz_convert(LOCAL_TIMEZONE).dt.tz_localize(None)
    elif not pd.api.types.is_datetime64_any_dtype(parsed):
        # Mixed formats/offsets can yield an object series; normalise via UTC first.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            utc_values = pd.to_datetime(series, errors=errors, utc=True)
        parsed = utc_values.dt.tz_convert(LOCAL_TIMEZONE).dt.tz_localize(None)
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
        sentinel_mask = numeric.isin([float(v) for v in MISSING_SENTINELS])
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
    # Direction 360 is equivalent to 0.
    direction = direction.where(direction < 360.0, 0.0)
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
