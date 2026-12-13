"""Compare a persistence baseline and a small LSTM on identical held-out targets."""
import argparse
import csv
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

HORIZONS = np.array([1, 3, 6])


def load_csv(path, column):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    times = [datetime.fromisoformat(row["time"]) for row in rows]
    if any(b - a != timedelta(hours=1) for a, b in zip(times, times[1:])):
        raise ValueError("Input must have unique, strictly increasing hourly timestamps with no gaps")
    series = np.array([float(row[column]) for row in rows])
    if not np.isfinite(series).all():
        raise ValueError("Input has non-finite values")
    return series


def make_split(series, lookback=24, train_fraction=0.8):
    if lookback < 1 or not 0 < train_fraction < 1:
        raise ValueError("Invalid lookback or train fraction")
    cut = int(len(series) * train_fraction)
    origins = np.arange(lookback - 1, len(series) - int(HORIZONS[-1]))
    targets = origins[:, None] + HORIZONS
    train = targets[:, -1] < cut
    test = targets[:, 0] >= cut
    if not train.any() or not test.any():
        raise ValueError("Not enough rows for both train and test windows")
    idx = origins[:, None] - np.arange(lookback - 1, -1, -1)
    return series[idx][train], series[targets][train], series[idx][test], series[targets][test]


def predict_lstm(x_train, y_train, x_test, epochs=12):
    import tensorflow as tf

    tf.keras.utils.set_random_seed(42)
    # Fit scaling only on the training input, then reuse it at evaluation.
    mean = x_train.mean()
    scale = x_train.std() or 1.0
    x = ((x_train - mean) / scale).astype("float32")[..., None]
    y = ((y_train - mean) / scale).astype("float32")
    model = tf.keras.Sequential([
        tf.keras.Input((x.shape[1], 1)),
        tf.keras.layers.LSTM(24),
        tf.keras.layers.Dense(len(HORIZONS)),
    ])
    model.compile(optimizer="adam", loss="mse")
    for _ in range(epochs):
        for start in range(0, len(x), 32):
            model.train_on_batch(x[start:start+32], y[start:start+32])
    x_eval = ((x_test - mean) / scale).astype("float32")[..., None]
    return model(x_eval, training=False).numpy() * scale + mean


def metrics(predicted, actual):
    error = predicted - actual
    return np.abs(error).mean(axis=0), np.sqrt(np.square(error).mean(axis=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_file", type=Path)
    parser.add_argument("--column", default="Wave_Height_Significant")
    parser.add_argument("--lookback", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--baseline-only", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    try:
        s = load_csv(args.csv_file, args.column)
        x_train, y_train, x_test, y_test = make_split(s, args.lookback)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    baseline = np.repeat(x_test[:, -1:], len(HORIZONS), axis=1)
    models = {"persistence": baseline}
    if not args.baseline_only:
        try:
            models["lstm"] = predict_lstm(x_train, y_train, x_test, args.epochs)
        except ImportError:
            parser.error("TensorFlow is required for LSTM; install requirements or use --baseline-only")
    print(f"chronological split: {len(x_train)} train windows, {len(x_test)} test windows per horizon")
    print("model,horizon_hours,mae,rmse")
    for name, predicted in models.items():
        mae, rmse = metrics(predicted, y_test)
        for horizon, m, r in zip(HORIZONS, mae, rmse):
            print(f"{name},{horizon},{m:.6f},{r:.6f}")


if __name__ == "__main__":
    main()
