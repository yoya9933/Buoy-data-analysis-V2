"""Statistical significance and confidence-interval helpers.

Only numpy is required so that the tests can run fully offline without scipy.
Provides moving-block bootstrap confidence intervals for MAE/RMSE and the
Diebold-Mariano forecast-comparison test with a Newey-West (HAC) variance
estimator and explicit degenerate-case protection.
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np

DEFAULT_CONFIDENCE = 0.95
DEFAULT_BOOTSTRAP_SAMPLES = 1000
DEFAULT_BLOCK_LENGTH = 24
DEFAULT_BOOTSTRAP_SEED = 2026


def _paired_finite(predicted, actual):
    pred = np.asarray(predicted, dtype=float).ravel()
    obs = np.asarray(actual, dtype=float).ravel()
    if pred.shape != obs.shape:
        raise ValueError("predicted and actual must have the same number of values")
    mask = np.isfinite(pred) & np.isfinite(obs)
    return pred[mask], obs[mask]


def _metric_from_signed_errors(errors: np.ndarray, metric: str) -> np.ndarray:
    errors = np.asarray(errors, dtype=float)
    if metric == "mae":
        return np.mean(np.abs(errors), axis=-1)
    if metric == "rmse":
        return np.sqrt(np.mean(errors ** 2, axis=-1))
    raise ValueError("metric must be 'mae' or 'rmse'")


def block_bootstrap_metric_ci(
    errors,
    metric: str = "mae",
    n_boot: int = DEFAULT_BOOTSTRAP_SAMPLES,
    block_length: int = DEFAULT_BLOCK_LENGTH,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> Dict:
    """Moving-block bootstrap confidence interval for a signed error series.

    Blocks are drawn with replacement from contiguous error segments to retain
    short-range autocorrelation typical of buoy time series. The random number
    generator is seeded so identical inputs always yield identical intervals.
    """
    signed = np.asarray(errors, dtype=float).ravel()
    signed = signed[np.isfinite(signed)]
    if metric not in ("mae", "rmse"):
        raise ValueError("metric must be 'mae' or 'rmse'")
    try:
        n_boot = int(n_boot)
    except (TypeError, ValueError):
        raise ValueError("n_boot must be a positive integer")
    if n_boot < 1:
        raise ValueError("n_boot must be a positive integer")
    try:
        block_length = int(block_length)
    except (TypeError, ValueError):
        raise ValueError("block_length must be a positive integer")
    if block_length < 1:
        raise ValueError("block_length must be a positive integer")
    try:
        confidence = float(confidence)
    except (TypeError, ValueError):
        raise ValueError("confidence must be in (0, 1)")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")

    count = int(len(signed))
    if count == 0:
        return {
            "metric": metric,
            "estimate": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "confidence": confidence,
            "n_boot": n_boot,
            "block_length": block_length,
            "seed": int(seed),
            "count": 0,
        }

    effective_block = min(block_length, count)
    estimate = float(_metric_from_signed_errors(signed, metric))
    n_blocks = int(math.ceil(count / effective_block))
    rng = np.random.default_rng(seed)
    max_start = count - effective_block
    starts = rng.integers(0, max_start + 1, size=(n_boot, n_blocks))
    offsets = np.arange(effective_block, dtype=int)
    indices = (starts[:, :, None] + offsets[None, None, :]).reshape(
        n_boot, n_blocks * effective_block
    )[:, :count]
    sampled = signed[indices]
    replicates = _metric_from_signed_errors(sampled, metric)
    alpha = 1.0 - confidence
    lower, upper = np.quantile(replicates, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {
        "metric": metric,
        "estimate": estimate,
        "ci_low": float(lower),
        "ci_high": float(upper),
        "confidence": confidence,
        "n_boot": n_boot,
        "block_length": int(effective_block),
        "seed": int(seed),
        "count": count,
    }


def block_bootstrap_ci(
    predicted,
    actual,
    metric: str = "mae",
    n_boot: int = DEFAULT_BOOTSTRAP_SAMPLES,
    block_length: int = DEFAULT_BLOCK_LENGTH,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> Dict:
    """Moving-block bootstrap confidence interval for forecast MAE/RMSE."""
    pred, obs = _paired_finite(predicted, actual)
    result = block_bootstrap_metric_ci(
        pred - obs,
        metric=metric,
        n_boot=n_boot,
        block_length=block_length,
        confidence=confidence,
        seed=seed,
    )
    return result


def newey_west_long_run_variance(values, lag: int = 0) -> float:
    """Newey-West HAC long-run variance with Bartlett kernel weights."""
    data = np.asarray(values, dtype=float).ravel()
    n = int(len(data))
    if n < 1:
        return float("nan")
    try:
        lag = int(lag)
    except (TypeError, ValueError):
        raise ValueError("lag must be a non-negative integer")
    if lag < 0:
        raise ValueError("lag must be a non-negative integer")
    max_lag = min(lag, n - 1)
    centered = data - float(np.mean(data))
    variance = float(np.dot(centered, centered) / n)
    for offset in range(1, max_lag + 1):
        weight = 1.0 - float(offset) / float(max_lag + 1.0)
        gamma = float(np.dot(centered[offset:], centered[:-offset]) / n)
        variance += 2.0 * weight * gamma
    return float(variance)


def diebold_mariano_test(
    forecast_a,
    forecast_b,
    actual,
    loss: str = "squared",
    hac_lag: Optional[int] = None,
    significance: float = 0.05,
) -> Dict:
    """Two-sided Diebold-Mariano test of equal predictive accuracy.

    Positive statistics mean forecast A has larger loss than forecast B
    (so B is preferred); negative statistics mean A is preferred. The variance
    of the mean loss differential uses a Newey-West HAC estimator. When the
    loss differential is constant (for example identical forecasts produce an
    all-zero difference) the test is marked ``degenerate`` and returns ``None``
    for the statistic and p-value instead of dividing by zero.
    """
    fa = np.asarray(forecast_a, dtype=float).ravel()
    fb = np.asarray(forecast_b, dtype=float).ravel()
    obs = np.asarray(actual, dtype=float).ravel()
    if fa.shape != fb.shape or fa.shape != obs.shape:
        raise ValueError(
            "forecast_a, forecast_b and actual must have the same number of values"
        )
    loss_key = str(loss).strip().lower()
    if loss_key in ("squared", "square", "mse", "l2"):
        loss_key = "squared"
    elif loss_key in ("absolute", "abs", "mae", "l1"):
        loss_key = "absolute"
    else:
        raise ValueError("loss must be 'squared' or 'absolute'")
    try:
        significance = float(significance)
    except (TypeError, ValueError):
        raise ValueError("significance must be in (0, 1)")
    if not 0.0 < significance < 1.0:
        raise ValueError("significance must be in (0, 1)")
    explicit_lag = None
    if hac_lag is not None:
        try:
            explicit_lag = int(hac_lag)
        except (TypeError, ValueError):
            raise ValueError("hac_lag must be a non-negative integer")
        if explicit_lag < 0:
            raise ValueError("hac_lag must be a non-negative integer")

    mask = np.isfinite(fa) & np.isfinite(fb) & np.isfinite(obs)
    fa, fb, obs = fa[mask], fb[mask], obs[mask]
    n = int(len(obs))
    error_a = fa - obs
    error_b = fb - obs
    if loss_key == "squared":
        loss_a = error_a ** 2
        loss_b = error_b ** 2
    else:
        loss_a = np.abs(error_a)
        loss_b = np.abs(error_b)
    mean_loss_a = float(np.mean(loss_a)) if n else float("nan")
    mean_loss_b = float(np.mean(loss_b)) if n else float("nan")

    if n < 2:
        return {
            "loss": loss_key,
            "count": n,
            "hac_lag": 0,
            "mean_loss_a": mean_loss_a,
            "mean_loss_b": mean_loss_b,
            "mean_loss_diff": float("nan"),
            "long_run_variance": float("nan"),
            "statistic": None,
            "p_value": None,
            "significant": False,
            "significance": significance,
            "degenerate": True,
            "preferred": "tie",
        }

    differences = loss_a - loss_b
    mean_diff = float(np.mean(differences))
    if explicit_lag is None:
        resolved_lag = int(math.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))
    else:
        resolved_lag = explicit_lag
    resolved_lag = min(resolved_lag, n - 1)
    long_run_variance = newey_west_long_run_variance(differences, resolved_lag)
    scale = float(np.mean(differences ** 2))
    tolerance = 1e-12 * scale if math.isfinite(scale) else 0.0
    if not math.isfinite(long_run_variance) or long_run_variance <= tolerance:
        return {
            "loss": loss_key,
            "count": n,
            "hac_lag": resolved_lag,
            "mean_loss_a": mean_loss_a,
            "mean_loss_b": mean_loss_b,
            "mean_loss_diff": mean_diff,
            "long_run_variance": (
                long_run_variance if math.isfinite(long_run_variance) else None
            ),
            "statistic": None,
            "p_value": None,
            "significant": False,
            "significance": significance,
            "degenerate": True,
            "preferred": "tie",
        }

    variance_of_mean = long_run_variance / float(n)
    statistic = mean_diff / math.sqrt(variance_of_mean)
    p_value = math.erfc(abs(statistic) / math.sqrt(2.0))
    if statistic < 0:
        preferred = "a"
    elif statistic > 0:
        preferred = "b"
    else:
        preferred = "tie"
    return {
        "loss": loss_key,
        "count": n,
        "hac_lag": resolved_lag,
        "mean_loss_a": mean_loss_a,
        "mean_loss_b": mean_loss_b,
        "mean_loss_diff": mean_diff,
        "long_run_variance": float(long_run_variance),
        "statistic": float(statistic),
        "p_value": float(p_value),
        "significant": bool(p_value < significance),
        "significance": significance,
        "degenerate": False,
        "preferred": preferred,
    }
