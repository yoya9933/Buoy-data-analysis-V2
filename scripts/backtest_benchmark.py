#!/usr/bin/env python3
"""離線多基線海況預報回測評測腳本。

僅依賴 Python 標準庫、numpy 與 pandas，可在無 API 金鑰環境下直接執行：
- 預設使用確定性的示範浮標資料，並包含數個跨越高浪／強風門檻的風暴事件。
- 可用 --csv 注入真實觀測 CSV（支援單列標頭與 fetch.py 產生的三列標頭格式）。
- 對 1/3/6/12 小時步長評測 Persistence、滾動移動平均、指數平滑與線性趨勢外推。
- 額外提供海況風險分級與季節（東北季風季 vs 西南季風／颱風季）分層指標，
  並統計各基線模型的極端事件漏報率（FNR）與誤報率（FPR）。
- 輸出確定性 JSON 與繁體中文 Markdown 比較報告，預設不寫入版本控制追蹤區。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from utils.core import (  # noqa: E402
    RISK_DANGER,
    RISK_SAFE,
    RISK_UNKNOWN,
    RISK_WARNING,
    clean_numeric_series,
    compute_error_metrics,
    evaluate_risk,
    generate_demo_buoy_data,
    generate_walk_forward_splits,
    parse_datetime_values,
)
from utils.stats import (  # noqa: E402
    block_bootstrap_ci,
    diebold_mariano_test,
)

DEFAULT_TARGETS = ("Wave_Height_Significant", "Wind_Speed")
DEFAULT_HORIZONS = (1, 3, 6, 12)
DEFAULT_MODELS = ("persistence", "moving_average", "exp_smoothing", "linear_trend")

TARGET_DISPLAY = {
    "Wave_Height_Significant": "示性波高 (m)",
    "Wind_Speed": "風速 (m/s)",
}
MODEL_DISPLAY = {
    "persistence": "Persistence 持續法",
    "moving_average": "滾動移動平均",
    "exp_smoothing": "指數平滑 (SES)",
    "linear_trend": "線性趨勢外推",
}
RISK_LABELS = [RISK_SAFE, RISK_WARNING, RISK_DANGER, RISK_UNKNOWN]
POSITIVE_RISK_LABELS = {RISK_WARNING, RISK_DANGER}

SEASON_NORTHEAST = "northeast_monsoon"
SEASON_SOUTHWEST = "southwest_monsoon"
SEASON_UNKNOWN = "unknown"
SEASON_LABELS = {
    SEASON_NORTHEAST: "東北季風季（10–3月）",
    SEASON_SOUTHWEST: "西南季風／颱風季（4–9月）",
    SEASON_UNKNOWN: "未知季節",
}
SEASON_ORDER = (SEASON_NORTHEAST, SEASON_SOUTHWEST, SEASON_UNKNOWN)
NORTHEAST_MONSOON_MONTHS = (10, 11, 12, 1, 2, 3)

DEFAULT_RISK_THRESHOLDS = {
    "Wave_Height_Significant": {"warning": 2.5, "danger": 4.0},
    "Wind_Speed": {"warning": 10.0, "danger": 17.0},
}

COLUMN_ALIASES = {
    "時間": "time",
    "觀測時間": "time",
    "日期": "time",
    "date": "time",
    "datetime": "time",
    "測站編號": "StationID",
    "風速": "Wind_Speed",
    "陣風": "Wind_Gust_Speed",
    "陣風風速": "Wind_Gust_Speed",
    "陣風_風速": "Wind_Gust_Speed",
    "風向": "Wind_Direction",
    "示性波高": "Wave_Height_Significant",
    "平均週期": "Wave_Mean_Period",
    "平均波週期": "Wave_Mean_Period",
    "波向": "Wave_Main_Direction",
    "波浪尖峰週期": "Wave_Peak_Period",
    "氣壓": "Air_Pressure",
    "氣溫": "Air_Temperature",
    "海溫": "Sea_Temperature",
    "海面溫度": "Sea_Temperature",
    "流速": "Current_Speed",
    "流向": "Current_Direction",
    "潮高": "Tide_Height",
}


def _normalize_column_name(column) -> str:
    cleaned = str(column).strip().lstrip("\ufeff")
    return COLUMN_ALIASES.get(cleaned, cleaned)


def _is_time_header(cells: Sequence) -> bool:
    for cell in cells:
        if _normalize_column_name(cell).lower() == "time":
            return True
    return False


def load_observations_csv(
    csv_path,
    station: Optional[str] = None,
    targets: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Load time series CSV, understanding both single and three-line headers."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"找不到 CSV 檔案：{path}")
    raw = pd.read_csv(path, header=None, dtype=str, keep_default_na=False)
    if raw.empty:
        raise ValueError(f"CSV 檔案為空：{path}")

    header_index = None
    for index in range(min(5, len(raw))):
        if _is_time_header(raw.iloc[index].tolist()):
            header_index = index
            break
    if header_index is None:
        raise ValueError("CSV 找不到可辨識的時間欄位標頭")

    columns = [_normalize_column_name(cell) for cell in raw.iloc[header_index].tolist()]
    frame = raw.iloc[header_index + 1 :].copy()
    frame.columns = columns
    frame = frame.loc[:, ~pd.Index(frame.columns).duplicated(keep="first")]
    if "time" not in frame.columns:
        raise ValueError("CSV 缺少時間欄位")

    frame["time"] = parse_datetime_values(frame["time"])
    frame = frame.dropna(subset=["time"])
    if frame.empty:
        raise ValueError("CSV 沒有可解析的時間資料")

    station_column = "StationID" if "StationID" in frame.columns else None
    if station_column is None:
        station_column = next(
            (
                column for column in frame.columns
                if str(column).strip().lower() in ("stationid", "station_id")
            ),
            None,
        )
    station_info = None
    if station_column is not None:
        station_ids = frame[station_column].astype(str).str.strip()
        has_station = station_ids.ne("")
        if station is not None:
            requested = str(station).strip()
            available = sorted(set(station_ids[has_station]))
            if not requested or requested not in available:
                available_text = ", ".join(available) if available else "（無）"
                raise ValueError(
                    f"找不到測站 {requested or '（空白）'}；可用測站：{available_text}"
                )
            frame = frame.loc[has_station & station_ids.eq(requested)].copy()
            station_info = {
                "id": requested,
                "selection": "explicit",
                "station_count": len(available),
            }
        elif has_station.any():
            valid_ids = station_ids[has_station]
            counts = valid_ids.value_counts()
            max_count = int(counts.max())
            selected = sorted(
                str(station_id)
                for station_id, count in counts.items()
                if int(count) == max_count
            )[0]
            frame = frame.loc[has_station & station_ids.eq(selected)].copy()
            station_info = {
                "id": selected,
                "selection": "auto" if int(counts.size) > 1 else "single",
                "station_count": int(counts.size),
            }

    target_columns = list(dict.fromkeys(targets if targets is not None else DEFAULT_TARGETS))
    for column in target_columns:
        if column in frame.columns and column not in ("time", station_column):
            frame[column] = clean_numeric_series(frame[column], param=column)

    frame = frame.sort_values("time", kind="stable").drop_duplicates(
        subset=["time"], keep="last"
    )
    frame = frame.reset_index(drop=True)
    if station_info is not None:
        frame.attrs["station"] = station_info
    return frame


def generate_benchmark_demo_data(
    hours: int = 504,
    start: str = "2025-01-01",
    seed: int = 2026,
) -> pd.DataFrame:
    """Deterministic credential-free demo data including high-risk storm events."""
    frame = generate_demo_buoy_data(hours=hours, start=start, seed=seed)
    length = len(frame)
    index = np.arange(length, dtype=float)
    wave = frame["Wave_Height_Significant"].to_numpy(dtype=float)
    wind = frame["Wind_Speed"].to_numpy(dtype=float)
    storms = (
        (min(72, max(0, length // 3)), 2.6, 11.0, 5.0),
        (min(216, max(0, 2 * length // 3)), 3.2, 13.0, 6.0),
        (max(0, length - 72), 2.4, 10.5, 4.5),
    )
    for center, wave_boost, wind_boost, width in storms:
        pulse = np.exp(-0.5 * ((index - center) / width) ** 2)
        wave = wave + wave_boost * pulse
        wind = wind + wind_boost * pulse
    frame["Wave_Height_Significant"] = np.round(np.clip(wave, 0.0, None), 3)
    frame["Wind_Speed"] = np.round(np.clip(wind, 0.0, None), 3)
    return frame


def _as_series(values) -> np.ndarray:
    return np.asarray(values, dtype=float).ravel()


def predict_persistence(values, horizon: int = 1) -> np.ndarray:
    series = _as_series(values)
    return series.copy()


def predict_moving_average(values, window: int = 6) -> np.ndarray:
    series = _as_series(values)
    window = int(window)
    if window < 1:
        raise ValueError("window must be a positive integer")
    predictions = np.full(len(series), np.nan, dtype=float)
    if len(series) < window:
        return predictions
    windows = np.lib.stride_tricks.sliding_window_view(series, window)
    valid = np.isfinite(windows).all(axis=1)
    means = np.mean(windows, axis=1)
    predictions[window - 1 :] = np.where(valid, means, np.nan)
    return predictions


def predict_exponential_smoothing(values, alpha: float = 0.3) -> np.ndarray:
    series = _as_series(values)
    alpha = float(alpha)
    if not 0.0 < alpha <= 1.0:
        raise ValueError("alpha must be in (0, 1]")
    predictions = np.full(len(series), np.nan, dtype=float)
    level = np.nan
    for index, value in enumerate(series):
        if not np.isfinite(value):
            predictions[index] = level
            continue
        if not np.isfinite(level):
            level = value
        else:
            level = alpha * value + (1.0 - alpha) * level
        predictions[index] = level
    return predictions


def predict_linear_trend(values, window: int = 12, horizon: int = 1) -> np.ndarray:
    series = _as_series(values)
    window = int(window)
    horizon = int(horizon)
    if window < 2:
        raise ValueError("trend window must be at least 2")
    if horizon < 1:
        raise ValueError("horizon must be a positive integer")
    predictions = np.full(len(series), np.nan, dtype=float)
    if len(series) < window:
        return predictions
    windows = np.lib.stride_tricks.sliding_window_view(series, window)
    valid = np.isfinite(windows).all(axis=1)
    x = np.arange(window, dtype=float)
    x_mean = x.mean()
    denominator = float(np.sum((x - x_mean) ** 2))
    means = windows.mean(axis=1)
    slopes = np.sum((windows - means[:, None]) * (x - x_mean), axis=1) / denominator
    target_x = (window - 1) + horizon
    future = means + slopes * (target_x - x_mean)
    predictions[window - 1 :] = np.where(valid, future, np.nan)
    return predictions


def predict_model(
    model: str,
    values,
    horizon: int,
    params: Dict[str, float],
) -> np.ndarray:
    if model == "persistence":
        return predict_persistence(values, horizon)
    if model == "moving_average":
        return predict_moving_average(values, params.get("window", 6))
    if model == "exp_smoothing":
        return predict_exponential_smoothing(values, params.get("alpha", 0.3))
    if model == "linear_trend":
        return predict_linear_trend(
            values,
            window=params.get("trend_window", 12),
            horizon=horizon,
        )
    raise ValueError(f"Unsupported model: {model}")


def _ratio(numerator: int, denominator: int) -> Optional[float]:
    if denominator == 0:
        return None
    return float(numerator) / float(denominator)


def compute_risk_metrics(predicted, actual, thresholds: Dict) -> Dict:
    """Compute multi-level confusion matrix and warning-or-above detection metrics."""
    pred = _as_series(predicted)
    obs = _as_series(actual)
    if pred.shape != obs.shape:
        raise ValueError("predicted and actual must have the same number of values")
    mask = np.isfinite(pred) & np.isfinite(obs)
    pred, obs = pred[mask], obs[mask]

    label_index = {label: index for index, label in enumerate(RISK_LABELS)}
    confusion = [[0 for _ in RISK_LABELS] for _ in RISK_LABELS]
    actual_labels = []
    predicted_labels = []
    for actual_value, predicted_value in zip(obs, pred):
        actual_label = evaluate_risk(actual_value, thresholds)
        predicted_label = evaluate_risk(predicted_value, thresholds)
        actual_labels.append(actual_label)
        predicted_labels.append(predicted_label)
        confusion[label_index[actual_label]][label_index[predicted_label]] += 1

    tp = fp = fn = tn = 0
    known_count = 0
    level_matches = 0
    for actual_label, predicted_label in zip(actual_labels, predicted_labels):
        if actual_label == RISK_UNKNOWN or predicted_label == RISK_UNKNOWN:
            continue
        known_count += 1
        if actual_label == predicted_label:
            level_matches += 1
        actual_positive = actual_label in POSITIVE_RISK_LABELS
        predicted_positive = predicted_label in POSITIVE_RISK_LABELS
        if actual_positive and predicted_positive:
            tp += 1
        elif actual_positive and not predicted_positive:
            fn += 1
        elif not actual_positive and predicted_positive:
            fp += 1
        else:
            tn += 1

    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, tp + fn)
    if tp + fp + fn == 0:
        f1 = None
    elif tp == 0 or precision is None or recall is None:
        f1 = 0.0
    elif precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2.0 * precision * recall / (precision + recall)

    return {
        "count": int(len(obs)),
        "known_count": int(known_count),
        "confusion_matrix": {"labels": list(RISK_LABELS), "matrix": confusion},
        "binary_confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": _ratio(tp + tn, known_count),
        "level_hit_rate": _ratio(level_matches, known_count),
        "false_negative_rate": _ratio(fn, fn + tp),
        "false_positive_rate": _ratio(fp, fp + tn),
        "specificity": _ratio(tn, tn + fp),
    }


def classify_season(timestamp) -> str:
    """Map a timestamp to northeast-monsoon vs southwest-monsoon/typhoon season."""
    if timestamp is None:
        return SEASON_UNKNOWN
    try:
        stamp = pd.Timestamp(timestamp)
    except (TypeError, ValueError):
        return SEASON_UNKNOWN
    if pd.isna(stamp):
        return SEASON_UNKNOWN
    if stamp.month in NORTHEAST_MONSOON_MONTHS:
        return SEASON_NORTHEAST
    return SEASON_SOUTHWEST


def _regression_metrics_block(predicted, actual) -> Dict:
    metrics = compute_error_metrics(predicted, actual, None)
    metrics["pearson_r"] = metrics.pop("correlation")
    return metrics


def compute_stratified_metrics(
    predicted,
    actual,
    thresholds: Dict,
    times=None,
) -> Dict:
    """Evaluate regression/risk metrics by actual sea state and season slices."""
    pred = _as_series(predicted)
    obs = _as_series(actual)
    if pred.shape != obs.shape:
        raise ValueError("predicted and actual must have the same number of values")
    if times is not None:
        time_series = pd.Series(times).reset_index(drop=True)
        if len(time_series) != len(obs):
            raise ValueError("times must match the number of observations")
        parsed_times = parse_datetime_values(time_series)
        season_array = np.array(
            [classify_season(value) for value in parsed_times], dtype=object
        )
    else:
        season_array = np.array([SEASON_UNKNOWN] * len(obs), dtype=object)

    finite = np.isfinite(pred) & np.isfinite(obs)
    level_labels = np.array(
        [evaluate_risk(value, thresholds) for value in obs], dtype=object
    )
    sea_state = {}
    for level in RISK_LABELS:
        mask = finite & (level_labels == level)
        sea_state[level] = {
            "count": int(mask.sum()),
            "regression": _regression_metrics_block(pred[mask], obs[mask]),
        }

    season = {}
    for key in SEASON_ORDER:
        mask = finite & (season_array == key)
        season[key] = {
            "label": SEASON_LABELS[key],
            "count": int(mask.sum()),
            "regression": _regression_metrics_block(pred[mask], obs[mask]),
            "risk": compute_risk_metrics(pred[mask], obs[mask], thresholds),
        }
    return {"sea_state": sea_state, "season": season}


def evaluate_backtest(
    series,
    model: str,
    horizon: int,
    params: Dict[str, float],
    thresholds: Dict,
    times=None,
) -> Dict:
    values = _as_series(series)
    horizon = int(horizon)
    if horizon < 1:
        raise ValueError("horizon must be a positive integer")
    if len(values) <= horizon:
        return {
            "regression": _regression_metrics_block([], []),
            "risk": compute_risk_metrics([], [], thresholds),
            "stratified": compute_stratified_metrics([], [], thresholds, None),
        }
    predictions = predict_model(model, values, horizon, params)
    origins = predictions[: len(values) - horizon]
    targets = values[horizon:]
    target_times = None
    if times is not None:
        time_series = pd.Series(times).reset_index(drop=True)
        if len(time_series) >= len(values):
            parsed_times = parse_datetime_values(
                time_series.iloc[: len(values)].reset_index(drop=True)
            )
            target_lookup = {}
            for index, stamp in enumerate(parsed_times):
                if not pd.isna(stamp):
                    target_lookup.setdefault(stamp, index)
            origin_indices = []
            target_indices = []
            horizon_delta = pd.Timedelta(hours=horizon)
            for index, stamp in enumerate(parsed_times):
                if pd.isna(stamp):
                    continue
                target_index = target_lookup.get(stamp + horizon_delta)
                if target_index is not None and target_index > index:
                    origin_indices.append(index)
                    target_indices.append(target_index)
            origin_array = np.asarray(origin_indices, dtype=int)
            target_array = np.asarray(target_indices, dtype=int)
            origins = predictions[origin_array]
            targets = values[target_array]
            target_times = parsed_times.iloc[target_array].reset_index(drop=True)
    regression = _regression_metrics_block(origins, targets)
    risk = compute_risk_metrics(origins, targets, thresholds)
    stratified = compute_stratified_metrics(origins, targets, thresholds, target_times)
    return {"regression": regression, "risk": risk, "stratified": stratified}


def _time_at(times, index) -> Optional[str]:
    if times is None or index < 0 or index >= len(times):
        return None
    value = times.iloc[index]
    if pd.isna(value):
        return None
    return str(value)


def _fold_stat_summary(folds: Sequence[Dict], metric: str) -> Dict:
    values = np.array(
        [fold["metrics"].get(metric, float("nan")) for fold in folds],
        dtype=float,
    )
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return {
            "mean": float("nan"),
            "std": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
        }
    std = float(np.std(finite, ddof=1)) if finite.size > 1 else 0.0
    return {
        "mean": float(np.mean(finite)),
        "std": std,
        "min": float(np.min(finite)),
        "max": float(np.max(finite)),
    }


def _validate_walk_forward_split(
    split: Dict,
    horizon: int,
    gap: int,
    n_pairs: int,
) -> bool:
    train_end = int(split["train_end"])
    test_start = int(split["test_start"])
    test_end = int(split["test_end"])
    if train_end > test_start - gap:
        raise RuntimeError("walk-forward split violates embargo constraint")
    if train_end > test_start:
        raise RuntimeError("walk-forward training must end before validation")
    if np.intersect1d(split["train_indices"], split["test_indices"]).size:
        raise RuntimeError("walk-forward split has overlapping indices")
    if test_start < 0 or test_end > n_pairs:
        raise RuntimeError("walk-forward split exceeds valid sample range")
    train_label_end = train_end - 1 + horizon
    test_target_start = test_start + horizon
    if train_label_end >= test_target_start:
        raise RuntimeError(
            "walk-forward training labels overlap validation target period"
        )
    if gap < horizon:
        raise RuntimeError(
            "walk-forward embargo must be at least the forecast horizon"
        )
    return True


def run_walk_forward_benchmark(
    frame: pd.DataFrame,
    targets: Sequence[str],
    horizons: Sequence[int],
    models: Sequence[str],
    thresholds_map: Dict[str, Dict],
    model_params: Dict[str, Dict],
    source_description: str,
    n_splits: int = 5,
    mode: str = "expanding",
    base_gap: int = 0,
    train_window: Optional[int] = None,
    bootstrap_samples: int = 1000,
    block_length: int = 24,
    confidence: float = 0.95,
    bootstrap_seed: int = 2026,
) -> Dict:
    available_targets = [target for target in targets if target in frame.columns]
    if not available_targets:
        raise ValueError("資料中找不到任何可評測的目標參數")
    times = frame["time"] if "time" in frame.columns else pd.Series(dtype="datetime64[ns]")
    aligned_times = (
        pd.Series(times).reset_index(drop=True)
        if len(times) == len(frame) and len(frame) > 0
        else None
    )

    splits_by_horizon = {}
    splits_metadata = []
    for horizon in horizons:
        horizon = int(horizon)
        n_pairs = len(frame) - horizon
        if n_pairs < 2:
            raise ValueError(
                f"資料筆數不足以進行 {horizon}h 的 Walk-Forward 驗證"
            )
        effective_gap = int(base_gap) + horizon
        splits = generate_walk_forward_splits(
            n_samples=n_pairs,
            n_splits=n_splits,
            gap=effective_gap,
            mode=mode,
            train_window=train_window,
        )
        fold_splits = []
        for split in splits:
            if not _validate_walk_forward_split(
                split, horizon=horizon, gap=effective_gap, n_pairs=n_pairs
            ):
                raise RuntimeError("walk-forward leakage check failed")
            train_label_end = int(split["train_end"]) - 1 + horizon
            test_target_start = int(split["test_start"]) + horizon
            fold_splits.append({
                "fold": int(split["fold"]),
                "train_start_index": int(split["train_start"]),
                "train_end_index": int(split["train_end"]),
                "test_start_index": int(split["test_start"]),
                "test_end_index": int(split["test_end"]),
                "train_size": int(split["train_size"]),
                "test_size": int(split["test_size"]),
                "gap": int(effective_gap),
                "train_last_label_index": int(train_label_end),
                "test_target_start_index": int(test_target_start),
                "train_last_label_time": _time_at(aligned_times, train_label_end),
                "test_start_time": _time_at(aligned_times, test_target_start),
                "test_end_time": _time_at(
                    aligned_times, int(split["test_end"]) - 1 + horizon
                ),
                "leakage_check_passed": True,
            })
        splits_by_horizon[horizon] = splits
        splits_metadata.append({
            "horizon_hours": horizon,
            "n_pairs": int(n_pairs),
            "gap": int(effective_gap),
            "n_splits": int(len(splits)),
            "folds": fold_splits,
        })

    results_rows = []
    for target in available_targets:
        series = frame[target].to_numpy(dtype=float)
        for horizon in horizons:
            horizon = int(horizon)
            splits = splits_by_horizon[horizon]
            effective_gap = int(base_gap) + horizon
            baseline_predictions = predict_persistence(series, horizon)
            reference_pooled_parts = [
                baseline_predictions[
                    int(split["test_start"]) : int(split["test_end"])
                ]
                for split in splits
            ]
            reference_pooled = np.concatenate(reference_pooled_parts)
            for model in models:
                model_params_for_model = model_params.get(model, {})
                fold_entries = []
                pooled_pred_parts = []
                pooled_actual_parts = []
                for split in splits:
                    test_start = int(split["test_start"])
                    test_end = int(split["test_end"])
                    prediction_start = (
                        int(split["train_start"])
                        if str(mode).strip().lower() == "rolling"
                        else 0
                    )
                    fold_series = series[prediction_start:test_end]
                    fold_model_predictions = predict_model(
                        model,
                        fold_series,
                        horizon,
                        model_params_for_model,
                    )
                    offset = test_start - prediction_start
                    fold_pred = fold_model_predictions[
                        offset : offset + (test_end - test_start)
                    ]
                    fold_actual = series[
                        test_start + horizon : test_end + horizon
                    ]
                    pooled_pred_parts.append(fold_pred)
                    pooled_actual_parts.append(fold_actual)
                    fold_metrics = _regression_metrics_block(fold_pred, fold_actual)
                    train_label_end = int(split["train_end"]) - 1 + horizon
                    test_target_start = test_start + horizon
                    fold_entries.append({
                        "fold": int(split["fold"]),
                        "train_start_index": int(split["train_start"]),
                        "train_end_index": int(split["train_end"]),
                        "test_start_index": test_start,
                        "test_end_index": test_end,
                        "gap": int(effective_gap),
                        "train_size": int(split["train_size"]),
                        "test_size": int(split["test_size"]),
                        "train_last_label_time": _time_at(
                            aligned_times, train_label_end
                        ),
                        "test_start_time": _time_at(
                            aligned_times, test_target_start
                        ),
                        "test_end_time": _time_at(
                            aligned_times, test_end - 1 + horizon
                        ),
                        "metrics": fold_metrics,
                    })

                pooled_pred = (
                    np.concatenate(pooled_pred_parts)
                    if pooled_pred_parts
                    else np.array([], dtype=float)
                )
                pooled_actual = (
                    np.concatenate(pooled_actual_parts)
                    if pooled_actual_parts
                    else np.array([], dtype=float)
                )
                pooled_metrics = _regression_metrics_block(pooled_pred, pooled_actual)
                bootstrap_intervals = {}
                for metric in ("mae", "rmse"):
                    bootstrap_intervals[metric] = block_bootstrap_ci(
                        pooled_pred,
                        pooled_actual,
                        metric=metric,
                        n_boot=bootstrap_samples,
                        block_length=block_length,
                        confidence=confidence,
                        seed=bootstrap_seed,
                    )
                dm_results = {}
                for loss in ("squared", "absolute"):
                    dm = diebold_mariano_test(
                        pooled_pred,
                        reference_pooled,
                        pooled_actual,
                        loss=loss,
                    )
                    statistic = dm.get("statistic")
                    if dm.get("degenerate") or statistic is None:
                        preferred_forecast = None
                    elif statistic < 0:
                        preferred_forecast = model
                    elif statistic > 0:
                        preferred_forecast = "persistence"
                    else:
                        preferred_forecast = None
                    dm_with_interpretation = dict(dm)
                    dm_with_interpretation["preferred_forecast"] = preferred_forecast
                    dm_results[loss] = dm_with_interpretation
                results_rows.append({
                    "target": target,
                    "model": model,
                    "horizon_hours": horizon,
                    "gap": int(effective_gap),
                    "fold_count": int(len(fold_entries)),
                    "folds": fold_entries,
                    "fold_summary": {
                        metric: _fold_stat_summary(fold_entries, metric)
                        for metric in ("mae", "rmse", "bias", "pearson_r")
                    },
                    "pooled": pooled_metrics,
                    "bootstrap_ci_95": bootstrap_intervals,
                    "dm_vs_persistence": dm_results,
                })

    metadata = {
        "enabled": True,
        "source": source_description,
        "walk_forward_splits": int(n_splits),
        "mode": str(mode),
        "base_gap": int(base_gap),
        "gap_rule": "effective_gap = base_gap + horizon_hours",
        "rolling_window": int(train_window) if train_window is not None else None,
        "bootstrap": {
            "samples": int(bootstrap_samples),
            "block_length": int(block_length),
            "confidence": float(confidence),
            "seed": int(bootstrap_seed),
        },
        "dm_reference_model": "persistence",
        "dm_losses": ["squared", "absolute"],
        "hac_estimator": "newey_west_bartlett",
        "leakage_check_passed": True,
        "splits_by_horizon": splits_metadata,
    }
    station_info = frame.attrs.get("station")
    if isinstance(station_info, dict):
        metadata["station"] = dict(station_info)
    return _json_safe({"metadata": metadata, "results": results_rows})


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        if not math.isfinite(number):
            return None
        return round(number, 6)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def run_benchmark(
    frame: pd.DataFrame,
    targets: Sequence[str],
    horizons: Sequence[int],
    models: Sequence[str],
    thresholds_map: Dict[str, Dict],
    model_params: Dict[str, Dict],
    source_description: str,
) -> Dict:
    available_targets = [target for target in targets if target in frame.columns]
    if not available_targets:
        raise ValueError("資料中找不到任何可評測的目標參數")
    times = frame["time"] if "time" in frame.columns else pd.Series(dtype="datetime64[ns]")
    aligned_times = (
        pd.Series(times).reset_index(drop=True)
        if len(times) == len(frame) and len(frame) > 0
        else None
    )
    metrics_rows = []
    for target in available_targets:
        series = frame[target].to_numpy(dtype=float)
        thresholds = thresholds_map.get(target, {})
        for horizon in horizons:
            for model in models:
                result = evaluate_backtest(
                    series=series,
                    model=model,
                    horizon=horizon,
                    params=model_params.get(model, {}),
                    thresholds=thresholds,
                    times=aligned_times,
                )
                metrics_rows.append({
                    "target": target,
                    "model": model,
                    "horizon_hours": int(horizon),
                    "regression": result["regression"],
                    "risk": result["risk"],
                    "stratified": result["stratified"],
                })

    metadata = {
        "source": source_description,
        "rows": int(len(frame)),
        "start_time": str(times.min()) if len(times) else None,
        "end_time": str(times.max()) if len(times) else None,
        "targets": available_targets,
        "horizons_hours": [int(horizon) for horizon in horizons],
        "models": list(models),
        "model_params": model_params,
        "risk_thresholds": {target: thresholds_map.get(target, {}) for target in available_targets},
        "positive_class": "warning_or_danger",
        "risk_labels": list(RISK_LABELS),
        "stratification": {
            "sea_state_levels": list(RISK_LABELS),
            "seasons": {key: SEASON_LABELS[key] for key in SEASON_ORDER},
            "season_reference_time": "forecast_target_time",
            "extreme_event_definition": "actual risk is warning_or_danger",
        },
    }
    station_info = frame.attrs.get("station")
    if isinstance(station_info, dict):
        metadata["station"] = dict(station_info)
    return _json_safe({"metadata": metadata, "metrics": metrics_rows})


def _format_number(value) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, int):
        return str(value)
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(number):
        return "N/A"
    return f"{number:.4f}"


def _format_ratio(value) -> str:
    if value is None:
        return "N/A"
    return f"{float(value):.4f}"


def _format_ci(ci_block) -> str:
    if not isinstance(ci_block, dict):
        return "N/A"
    low = ci_block.get("ci_low")
    high = ci_block.get("ci_high")
    if low is None or high is None:
        return "N/A"
    return f"[{_format_number(low)}, {_format_number(high)}]"


def _confidence_label(confidence) -> str:
    try:
        value = float(confidence)
    except (TypeError, ValueError):
        value = 0.95
    if not math.isfinite(value) or not 0.0 < value < 1.0:
        value = 0.95
    return f"{value * 100:g}%"


def _format_mean_std(stat_block) -> str:
    if not isinstance(stat_block, dict):
        return "N/A"
    mean = stat_block.get("mean")
    std = stat_block.get("std")
    if mean is None or std is None:
        return "N/A"
    return f"{_format_number(mean)} ± {_format_number(std)}"


def _build_walk_forward_markdown(walk_forward: Dict) -> List[str]:
    metadata = walk_forward["metadata"]
    rows = walk_forward["results"]
    bootstrap = metadata.get("bootstrap", {})
    confidence_label = _confidence_label(bootstrap.get("confidence"))
    lines = [
        "## Walk-Forward 滾動時序驗證（無資料洩漏）",
        f"- 驗證模式：{metadata.get('mode')}（Fold 數：{metadata.get('walk_forward_splits')}）",
        f"- Embargo 規則：{metadata.get('gap_rule')}（base_gap = {metadata.get('base_gap')}）",
        "- 區塊自助法（Moving Block Bootstrap）："
        f"n_boot = {bootstrap.get('samples')}，block_length = {bootstrap.get('block_length')}，"
        f"信賴水準 = {bootstrap.get('confidence')}，seed = {bootstrap.get('seed')}",
        "- Diebold-Mariano 檢定：參考模型為 Persistence，變異數採 Newey-West（Bartlett）HAC 估計，"
        "並同時報告平方誤差與絕對誤差損失",
        f"- 資料洩漏檢查：{'通過' if metadata.get('leakage_check_passed') else '未通過'}"
        "（每個 fold 的訓練結束嚴格早於驗證開始，且訓練標籤不重疊驗證目標期間）",
        "",
        "### Walk-Forward 切分區間（依步長）",
        "| 步長 | Fold | 訓練索引 [起,迄) | 驗證索引 [起,迄) | Embargo | 訓練最後標籤時間 | 驗證起始目標時間 | 洩漏檢查 |",
        "|---:|---:|---|---|---:|---|---|---|",
    ]
    for split_info in metadata.get("splits_by_horizon", []):
        horizon = split_info.get("horizon_hours")
        for fold in split_info.get("folds", []):
            lines.append(
                "| {h}h | {fold} | [{ts}, {te}) | [{vs}, {ve}) | {gap} | {train_time} | {test_time} | {check} |".format(
                    h=horizon,
                    fold=fold.get("fold"),
                    ts=fold.get("train_start_index"),
                    te=fold.get("train_end_index"),
                    vs=fold.get("test_start_index"),
                    ve=fold.get("test_end_index"),
                    gap=fold.get("gap"),
                    train_time=fold.get("train_last_label_time") or "N/A",
                    test_time=fold.get("test_start_time") or "N/A",
                    check="通過" if fold.get("leakage_check_passed") else "未通過",
                )
            )
    lines.append("")

    target_order = list(dict.fromkeys(row["target"] for row in rows))
    for target in target_order:
        target_rows = [row for row in rows if row["target"] == target]
        lines.append(f"## Walk-Forward 彙總：{TARGET_DISPLAY.get(target, target)}（{target}）")
        lines.append("")
        lines.append(f"### 匯總誤差、Fold 穩定性與 {confidence_label} 區塊自助法信賴區間")
        lines.append(
            f"| 步長 | 模型 | Fold 數 | 樣本數 | MAE | MAE {confidence_label} CI | RMSE | RMSE {confidence_label} CI | Fold MAE 均值 ± 標準差 | Fold RMSE 均值 ± 標準差 |"
        )
        lines.append("|---:|---|---:|---:|---:|---|---:|---|---|---|")
        for horizon in sorted({row["horizon_hours"] for row in target_rows}):
            for model in [row["model"] for row in target_rows if row["horizon_hours"] == horizon]:
                matches = [
                    row for row in target_rows
                    if row["horizon_hours"] == horizon and row["model"] == model
                ]
                if not matches:
                    continue
                row = matches[0]
                pooled = row.get("pooled", {})
                intervals = row.get("bootstrap_ci_95", {})
                summary = row.get("fold_summary", {})
                lines.append(
                    "| {h}h | {model_display} | {folds} | {count} | {mae} | {mae_ci} | {rmse} | {rmse_ci} | {fold_mae} | {fold_rmse} |".format(
                        h=horizon,
                        model_display=MODEL_DISPLAY.get(model, model),
                        folds=row.get("fold_count"),
                        count=pooled.get("count"),
                        mae=_format_number(pooled.get("mae")),
                        mae_ci=_format_ci(intervals.get("mae")),
                        rmse=_format_number(pooled.get("rmse")),
                        rmse_ci=_format_ci(intervals.get("rmse")),
                        fold_mae=_format_mean_std(summary.get("mae")),
                        fold_rmse=_format_mean_std(summary.get("rmse")),
                    )
                )
        lines.append("")

        loss_display = {
            "squared": "平方誤差 (Squared)",
            "absolute": "絕對誤差 (Absolute)",
        }
        lines.append("### 相對 Persistence 的 Diebold-Mariano 檢定量（HAC / Newey-West）")
        lines.append(
            "| 步長 | 模型 | 損失函數 | 樣本數 | 平均損失差 (模型−Persistence) | 長期變異數 | DM 統計量 | p-value | 顯著 (α=0.05) | 較優預測 |"
        )
        lines.append("|---:|---|---|---:|---:|---:|---:|---:|---|---|")
        for horizon in sorted({row["horizon_hours"] for row in target_rows}):
            for model in [row["model"] for row in target_rows if row["horizon_hours"] == horizon]:
                matches = [
                    row for row in target_rows
                    if row["horizon_hours"] == horizon and row["model"] == model
                ]
                if not matches:
                    continue
                row = matches[0]
                dm_block = row.get("dm_vs_persistence", {})
                for loss in ("squared", "absolute"):
                    dm = dm_block.get(loss, {})
                    degenerate = bool(dm.get("degenerate"))
                    preferred = dm.get("preferred_forecast")
                    if degenerate or preferred is None:
                        preferred_text = "無法判定（零差異退化）"
                    elif preferred == "persistence":
                        preferred_text = MODEL_DISPLAY.get("persistence", "Persistence 持續法")
                    else:
                        preferred_text = MODEL_DISPLAY.get(preferred, preferred)
                    lines.append(
                        "| {h}h | {model_display} | {loss_display} | {count} | {diff} | {var} | {stat} | {pval} | {sig} | {preferred} |".format(
                            h=horizon,
                            model_display=MODEL_DISPLAY.get(model, model),
                            loss_display=loss_display.get(loss, loss),
                            count=dm.get("count"),
                            diff=_format_number(dm.get("mean_loss_diff")),
                            var=_format_number(dm.get("long_run_variance")),
                            stat=_format_number(dm.get("statistic")),
                            pval=_format_number(dm.get("p_value")),
                            sig="是" if dm.get("significant") else "否",
                            preferred=preferred_text,
                        )
                    )
        lines.append("")

        lines.append("### 各 Fold 驗證誤差")
        lines.append("| 步長 | 模型 | Fold | 訓練樣本 | 驗證樣本 | MAE | RMSE | Bias | Pearson r |")
        lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|")
        for horizon in sorted({row["horizon_hours"] for row in target_rows}):
            for model in [row["model"] for row in target_rows if row["horizon_hours"] == horizon]:
                matches = [
                    row for row in target_rows
                    if row["horizon_hours"] == horizon and row["model"] == model
                ]
                if not matches:
                    continue
                row = matches[0]
                for fold in row.get("folds", []):
                    metrics = fold.get("metrics", {})
                    lines.append(
                        "| {h}h | {model_display} | {fold} | {train_size} | {test_size} | {mae} | {rmse} | {bias} | {r} |".format(
                            h=horizon,
                            model_display=MODEL_DISPLAY.get(model, model),
                            fold=fold.get("fold"),
                            train_size=fold.get("train_size"),
                            test_size=fold.get("test_size"),
                            mae=_format_number(metrics.get("mae")),
                            rmse=_format_number(metrics.get("rmse")),
                            bias=_format_number(metrics.get("bias")),
                            r=_format_number(metrics.get("pearson_r")),
                        )
                    )
        lines.append("")
    return lines


def build_markdown_report(results: Dict) -> str:
    metadata = results["metadata"]
    lines = [
        "# 海況預報多基線回測評測報告",
        "",
        "## 資料與實驗設定",
        f"- 資料來源：{metadata['source']}",
    ]
    station_info = metadata.get("station")
    if isinstance(station_info, dict) and station_info.get("id") is not None:
        station_id = station_info.get("id")
        station_count = station_info.get("station_count", 1)
        selection = station_info.get("selection")
        if selection == "explicit":
            lines.append(
                f"- 測站：{station_id}（由 --station 指定；資料共 {station_count} 個測站）"
            )
        elif selection == "auto":
            lines.append(
                f"- 測站：{station_id}（資料共 {station_count} 個測站，"
                "依有效資料筆數最多自動選取；同筆數依測站編號排序）"
            )
        else:
            lines.append(f"- 測站：{station_id}")
    lines.extend([
        f"- 資料筆數：{metadata['rows']} 筆（{metadata['start_time']} 至 {metadata['end_time']}）",
        f"- 評測目標：{', '.join(TARGET_DISPLAY.get(t, t) for t in metadata['targets'])}",
        f"- 預測步長：{', '.join(str(h) + 'h' for h in metadata['horizons_hours'])}",
        f"- 基線模型：{', '.join(MODEL_DISPLAY.get(m, m) for m in metadata['models'])}",
    ])
    params = metadata.get("model_params", {})
    if params:
        lines.append(
            "- 模型參數："
            + "；".join(
                f"{MODEL_DISPLAY.get(model, model)}={params[model]}"
                for model in metadata["models"]
                if model in params
            )
        )
    lines.append("- 高風險正類定義：風險分級為「警告」或「危險」（≥ 警告門檻）")
    lines.append("")

    for target in metadata["targets"]:
        target_rows = [row for row in results["metrics"] if row["target"] == target]
        thresholds = metadata["risk_thresholds"].get(target, {})
        lines.append(f"## {TARGET_DISPLAY.get(target, target)}（{target}）")
        lines.append(
            f"風險門檻：警告 ≥ {thresholds.get('warning', 'N/A')}，"
            f"危險 ≥ {thresholds.get('danger', 'N/A')}"
        )
        lines.append("")
        lines.append("### 迴歸誤差與相關性指標")
        lines.append("| 步長 | 模型 | 樣本數 | MAE | RMSE | Bias | Pearson r |")
        lines.append("|---:|---|---:|---:|---:|---:|---:|")
        for horizon in metadata["horizons_hours"]:
            for model in metadata["models"]:
                matches = [
                    row for row in target_rows
                    if row["horizon_hours"] == horizon and row["model"] == model
                ]
                if not matches:
                    continue
                regression = matches[0]["regression"]
                lines.append(
                    "| {h}h | {model} | {count} | {mae} | {rmse} | {bias} | {r} |".format(
                        h=horizon,
                        model=MODEL_DISPLAY.get(model, model),
                        count=regression.get("count", 0),
                        mae=_format_number(regression.get("mae")),
                        rmse=_format_number(regression.get("rmse")),
                        bias=_format_number(regression.get("bias")),
                        r=_format_number(regression.get("pearson_r")),
                    )
                )
        lines.append("")

        lines.append("### 高浪／強風風險分級命中率")
        lines.append("| 步長 | 模型 | 樣本數 | Precision | Recall | F1 | Accuracy | 分級命中率 | TP/FP/FN/TN |")
        lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---|")
        for horizon in metadata["horizons_hours"]:
            for model in metadata["models"]:
                matches = [
                    row for row in target_rows
                    if row["horizon_hours"] == horizon and row["model"] == model
                ]
                if not matches:
                    continue
                risk = matches[0]["risk"]
                binary = risk["binary_confusion_matrix"]
                lines.append(
                    "| {h}h | {model} | {count} | {p} | {r} | {f1} | {acc} | {hit} | {tp}/{fp}/{fn}/{tn} |".format(
                        h=horizon,
                        model=MODEL_DISPLAY.get(model, model),
                        count=risk.get("count", 0),
                        p=_format_ratio(risk.get("precision")),
                        r=_format_ratio(risk.get("recall")),
                        f1=_format_ratio(risk.get("f1")),
                        acc=_format_ratio(risk.get("accuracy")),
                        hit=_format_ratio(risk.get("level_hit_rate")),
                        tp=binary["tp"],
                        fp=binary["fp"],
                        fn=binary["fn"],
                        tn=binary["tn"],
                    )
                )
        lines.append("")

        lines.append("### 極端事件漏報率與誤報率")
        lines.append("| 步長 | 模型 | 極端事件數 (TP+FN) | 漏報率 FNR | 誤報率 FPR | 特異度 |")
        lines.append("|---:|---|---:|---:|---:|---:|")
        for horizon in metadata["horizons_hours"]:
            for model in metadata["models"]:
                matches = [
                    row for row in target_rows
                    if row["horizon_hours"] == horizon and row["model"] == model
                ]
                if not matches:
                    continue
                risk = matches[0]["risk"]
                binary = risk["binary_confusion_matrix"]
                lines.append(
                    "| {h}h | {model} | {events} | {fnr} | {fpr} | {spec} |".format(
                        h=horizon,
                        model=MODEL_DISPLAY.get(model, model),
                        events=binary["tp"] + binary["fn"],
                        fnr=_format_ratio(risk.get("false_negative_rate")),
                        fpr=_format_ratio(risk.get("false_positive_rate")),
                        spec=_format_ratio(risk.get("specificity")),
                    )
                )
        lines.append("")

        lines.append("### 海況分級切片指標（依實際風險等級）")
        lines.append("| 步長 | 模型 | 海況分級 | 樣本數 | MAE | RMSE | Bias | Pearson r |")
        lines.append("|---:|---|---|---:|---:|---:|---:|---:|")
        for horizon in metadata["horizons_hours"]:
            for model in metadata["models"]:
                matches = [
                    row for row in target_rows
                    if row["horizon_hours"] == horizon and row["model"] == model
                ]
                if not matches:
                    continue
                sea_state = matches[0]["stratified"]["sea_state"]
                for level in RISK_LABELS:
                    stratum = sea_state.get(level, {})
                    regression = stratum.get("regression", {})
                    lines.append(
                        "| {h}h | {model} | {level} | {count} | {mae} | {rmse} | {bias} | {r} |".format(
                            h=horizon,
                            model=MODEL_DISPLAY.get(model, model),
                            level=level,
                            count=stratum.get("count", 0),
                            mae=_format_number(regression.get("mae")),
                            rmse=_format_number(regression.get("rmse")),
                            bias=_format_number(regression.get("bias")),
                            r=_format_number(regression.get("pearson_r")),
                        )
                    )
        lines.append("")

        lines.append("### 季節切片指標（依預測目標時間）")
        lines.append("| 步長 | 模型 | 季節 | 樣本數 | MAE | RMSE | Bias | Pearson r | FNR | FPR |")
        lines.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for horizon in metadata["horizons_hours"]:
            for model in metadata["models"]:
                matches = [
                    row for row in target_rows
                    if row["horizon_hours"] == horizon and row["model"] == model
                ]
                if not matches:
                    continue
                season = matches[0]["stratified"]["season"]
                for key in SEASON_ORDER:
                    stratum = season.get(key, {})
                    regression = stratum.get("regression", {})
                    risk = stratum.get("risk", {})
                    lines.append(
                        "| {h}h | {model} | {season} | {count} | {mae} | {rmse} | {bias} | {r} | {fnr} | {fpr} |".format(
                            h=horizon,
                            model=MODEL_DISPLAY.get(model, model),
                            season=stratum.get("label", SEASON_LABELS[key]),
                            count=stratum.get("count", 0),
                            mae=_format_number(regression.get("mae")),
                            rmse=_format_number(regression.get("rmse")),
                            bias=_format_number(regression.get("bias")),
                            r=_format_number(regression.get("pearson_r")),
                            fnr=_format_ratio(risk.get("false_negative_rate")),
                            fpr=_format_ratio(risk.get("false_positive_rate")),
                        )
                    )
        lines.append("")

        lines.append("### 風險分級混淆矩陣（實際 × 預測）")
        lines.append("| 步長 | 模型 | 實際\\預測 | 安全 | 警告 | 危險 | 未知 |")
        lines.append("|---:|---|---|---:|---:|---:|---:|")
        for horizon in metadata["horizons_hours"]:
            for model in metadata["models"]:
                matches = [
                    row for row in target_rows
                    if row["horizon_hours"] == horizon and row["model"] == model
                ]
                if not matches:
                    continue
                matrix = matches[0]["risk"]["confusion_matrix"]["matrix"]
                labels = matches[0]["risk"]["confusion_matrix"]["labels"]
                for row_index, label in enumerate(labels):
                    lines.append(
                        "| {h}h | {model} | {label} | {cells} |".format(
                            h=horizon,
                            model=MODEL_DISPLAY.get(model, model),
                            label=label,
                            cells=" | ".join(str(cell) for cell in matrix[row_index]),
                        )
                    )
        lines.append("")

    walk_forward = results.get("walk_forward")
    if walk_forward:
        lines.append("")
        lines.extend(_build_walk_forward_markdown(walk_forward))

    return "\n".join(lines).rstrip() + "\n"


def resolve_output_paths(output) -> Tuple[Path, Path]:
    path = Path(output)
    suffix = path.suffix.lower()
    if suffix == ".json":
        return path, path.with_suffix(".md")
    if suffix == ".md":
        return path.with_suffix(".json"), path
    return path / "backtest_results.json", path / "backtest_report.md"


def _parse_int_list(value: str) -> List[int]:
    horizons = []
    for token in str(value).split(","):
        token = token.strip()
        if not token:
            continue
        horizon = int(token)
        if horizon < 1:
            raise argparse.ArgumentTypeError("horizons must be positive integers")
        horizons.append(horizon)
    if not horizons:
        raise argparse.ArgumentTypeError("at least one horizon is required")
    return sorted(dict.fromkeys(horizons))


def _parse_str_list(value: str) -> List[str]:
    items = [token.strip() for token in str(value).split(",") if token.strip()]
    if not items:
        raise argparse.ArgumentTypeError("at least one value is required")
    return list(dict.fromkeys(items))


def load_thresholds_config(config_path: Optional[str]) -> Dict[str, Dict]:
    thresholds = {key: dict(value) for key, value in DEFAULT_RISK_THRESHOLDS.items()}
    if not config_path:
        return thresholds
    path = Path(config_path)
    with open(path, "r", encoding="utf-8") as handle:
        config = json.load(handle)
    configured = config.get("RISK_THRESHOLDS", {})
    if isinstance(configured, dict):
        for key, value in configured.items():
            if isinstance(value, dict):
                thresholds[key] = dict(value)
    return thresholds


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="離線多基線海況預報回測評測（Persistence／移動平均／指數平滑／線性趨勢）"
    )
    parser.add_argument(
        "--output",
        default="backtest_output",
        help="輸出目錄，或直接指定 .json／.md 檔案路徑（預設：backtest_output）",
    )
    parser.add_argument("--csv", dest="csv_path", default=None, help="真實觀測 CSV 路徑")
    parser.add_argument(
        "--station",
        default=None,
        help="多測站 CSV 中要篩選的測站編號；未指定時自動選取有效資料筆數最多的測站",
    )
    parser.add_argument(
        "--targets",
        default=",".join(DEFAULT_TARGETS),
        help="逗號分隔目標欄位（預設：Wave_Height_Significant,Wind_Speed）",
    )
    parser.add_argument(
        "--horizons",
        default=",".join(str(h) for h in DEFAULT_HORIZONS),
        help="逗號分隔預測步長（小時，預設：1,3,6,12）",
    )
    parser.add_argument(
        "--models",
        default=",".join(DEFAULT_MODELS),
        help="逗號分隔模型（persistence,moving_average,exp_smoothing,linear_trend）",
    )
    parser.add_argument("--hours", type=int, default=504, help="示範資料時數（預設：504）")
    parser.add_argument("--start", default="2025-01-01", help="示範資料起始時間")
    parser.add_argument("--seed", type=int, default=2026, help="示範資料亂數種子")
    parser.add_argument("--window", type=int, default=6, help="移動平均視窗（預設：6）")
    parser.add_argument("--trend-window", type=int, default=12, help="線性趨勢視窗（預設：12）")
    parser.add_argument("--alpha", type=float, default=0.3, help="指數平滑 alpha（預設：0.3）")
    parser.add_argument("--config", dest="config_path", default=None, help="選用 config.json 以覆寫風險門檻")
    parser.add_argument(
        "--walk-forward",
        action="store_true",
        help="啟用無資料洩漏 Walk-Forward 滾動時序驗證、區塊自助法 CI 與 Diebold-Mariano 檢定",
    )
    parser.add_argument(
        "--walk-forward-splits",
        type=int,
        default=5,
        help="Walk-Forward Fold 數（預設：5）",
    )
    parser.add_argument(
        "--walk-forward-mode",
        choices=("expanding", "rolling"),
        default="expanding",
        help="Walk-Forward 視窗模式（預設：expanding）",
    )
    parser.add_argument(
        "--walk-forward-gap",
        type=int,
        default=0,
        help="額外 embargo 步數；實際 gap = 此值 + 預測步長（預設：0）",
    )
    parser.add_argument(
        "--walk-forward-window",
        type=int,
        default=None,
        help="rolling 模式的固定訓練視窗長度（預設：沿用第一個 fold 訓練長度）",
    )
    parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=1000,
        help="區塊自助法重抽樣次數（預設：1000）",
    )
    parser.add_argument(
        "--bootstrap-block-length",
        type=int,
        default=24,
        help="區塊自助法區塊長度（預設：24）",
    )
    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=2026,
        help="區塊自助法亂數種子（預設：2026）",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.95,
        help="信賴區間水準（預設：0.95）",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    targets = _parse_str_list(args.targets)
    horizons = _parse_int_list(args.horizons)
    models = _parse_str_list(args.models)
    unknown_models = [model for model in models if model not in DEFAULT_MODELS]
    if unknown_models:
        parser.error(f"不支援的模型：{', '.join(unknown_models)}")
    if args.window < 1:
        parser.error("--window 必須為正整數")
    if args.trend_window < 2:
        parser.error("--trend-window 必須至少為 2")
    if not 0.0 < args.alpha <= 1.0:
        parser.error("--alpha 必須介於 (0, 1]")
    if args.walk_forward_splits < 1:
        parser.error("--walk-forward-splits 必須為正整數")
    if args.walk_forward_gap < 0:
        parser.error("--walk-forward-gap 必須為非負整數")
    if args.walk_forward_window is not None and args.walk_forward_window < 1:
        parser.error("--walk-forward-window 必須為正整數")
    if args.bootstrap_samples < 1:
        parser.error("--bootstrap-samples 必須為正整數")
    if args.bootstrap_block_length < 1:
        parser.error("--bootstrap-block-length 必須為正整數")
    if not 0.0 < args.confidence < 1.0:
        parser.error("--confidence 必須介於 (0, 1)")
    if args.station is not None and not args.csv_path:
        parser.error("--station 僅能與 --csv 一起使用")

    thresholds_map = load_thresholds_config(args.config_path)
    model_params = {
        "persistence": {},
        "moving_average": {"window": int(args.window)},
        "exp_smoothing": {"alpha": round(float(args.alpha), 6)},
        "linear_trend": {"trend_window": int(args.trend_window)},
    }

    if args.csv_path:
        try:
            frame = load_observations_csv(
                args.csv_path,
                station=args.station,
                targets=targets,
            )
        except ValueError as error:
            parser.error(str(error))
        source_description = f"CSV:{Path(args.csv_path).name}"
    else:
        frame = generate_benchmark_demo_data(
            hours=args.hours,
            start=args.start,
            seed=args.seed,
        )
        source_description = f"demo(credential-free, hours={args.hours}, seed={args.seed}, start={args.start})"

    results = run_benchmark(
        frame=frame,
        targets=targets,
        horizons=horizons,
        models=models,
        thresholds_map=thresholds_map,
        model_params=model_params,
        source_description=source_description,
    )
    if args.walk_forward:
        try:
            walk_forward = run_walk_forward_benchmark(
                frame=frame,
                targets=targets,
                horizons=horizons,
                models=models,
                thresholds_map=thresholds_map,
                model_params=model_params,
                source_description=source_description,
                n_splits=int(args.walk_forward_splits),
                mode=args.walk_forward_mode,
                base_gap=int(args.walk_forward_gap),
                train_window=args.walk_forward_window,
                bootstrap_samples=int(args.bootstrap_samples),
                block_length=int(args.bootstrap_block_length),
                confidence=float(args.confidence),
                bootstrap_seed=int(args.bootstrap_seed),
            )
        except ValueError as error:
            parser.error(str(error))
        results["walk_forward"] = walk_forward
        results = _json_safe(results)
    markdown = build_markdown_report(results)

    json_path, markdown_path = resolve_output_paths(args.output)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    for path in (json_path, markdown_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    with open(json_path, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(results, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    with open(markdown_path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(markdown)

    print(f"JSON 報告：{json_path}")
    print(f"Markdown 報告：{markdown_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
