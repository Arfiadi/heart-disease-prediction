"""Out-of-fold probability calibration and skops-safe serialization (no pickle)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import skops.io as sio
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss


def _safe_logit(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    clipped = np.clip(np.asarray(probs, dtype=float), eps, 1.0 - eps)
    return logit(clipped)


def _quick_ici(y_true: np.ndarray, y_prob: np.ndarray, sample_weight: np.ndarray | None = None) -> float:
    if len(y_true) < 20 or len(np.unique(y_prob)) < 5:
        return float(abs(np.average(y_true, weights=sample_weight) - np.average(y_prob, weights=sample_weight)))
    from statsmodels.nonparametric.smoothers_lowess import lowess

    smoothed = lowess(y_true, y_prob, frac=0.6, it=0, return_sorted=False)
    smoothed = np.clip(smoothed, 0.0, 1.0)
    return float(np.average(np.abs(y_prob - smoothed), weights=sample_weight))


def apply_platt_calibration(raw_probs: np.ndarray, intercept: float, slope: float) -> np.ndarray:
    """Apply monotonic Platt/sigmoid calibration in log-odds space."""
    if slope <= 0:
        raise ValueError("Platt calibration slope must be strictly positive for monotonicity")
    return np.clip(expit(intercept + slope * _safe_logit(raw_probs)), 0.0, 1.0)


def fit_oof_calibrator(
    oof_probs: np.ndarray,
    y_true: np.ndarray,
    sample_weight: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compare uncalibrated, Platt sigmoid, and isotonic calibration on OOF predictions.

    Selects Platt sigmoid (when slope > 0 and improves or matches Brier) over isotonic to avoid
    step-function overfitting at ~2.4% fatal CVD prevalence.
    """
    p = np.clip(np.asarray(oof_probs, dtype=float), 1e-6, 1.0 - 1e-6)
    y = np.asarray(y_true, dtype=int)
    w = np.asarray(sample_weight, dtype=float) if sample_weight is not None else None

    brier_uncal = float(brier_score_loss(y, p, sample_weight=w))
    ici_uncal = _quick_ici(y, p, sample_weight=w)

    # Platt scaling in logit space
    x_logit = _safe_logit(p).reshape(-1, 1)
    lr = LogisticRegression(C=100.0, solver="lbfgs", max_iter=1000)
    lr.fit(x_logit, y, sample_weight=w)
    slope = float(lr.coef_[0, 0])
    intercept = float(lr.intercept_[0])
    platt_valid = slope > 0.0
    if platt_valid:
        p_platt = apply_platt_calibration(p, intercept=intercept, slope=slope)
        brier_platt = float(brier_score_loss(y, p_platt, sample_weight=w))
        ici_platt = _quick_ici(y, p_platt, sample_weight=w)
    else:
        brier_platt = float("inf")
        ici_platt = float("inf")

    # Isotonic regression benchmark (diagnostic comparison only unless strictly monotonic & non-degenerate)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-5, y_max=0.999)
    p_iso = iso.fit_transform(p, y, sample_weight=w)
    brier_iso = float(brier_score_loss(y, p_iso, sample_weight=w))
    ici_iso = _quick_ici(y, p_iso, sample_weight=w)

    # Prefer Platt when valid and improves (or ties within 1e-5) Brier/ICI; otherwise uncalibrated.
    if platt_valid and (brier_platt <= brier_uncal + 1e-5 or ici_platt < ici_uncal * 0.9):
        method = "platt_sigmoid"
        params = {"method": method, "intercept": round(intercept, 8), "slope": round(slope, 8)}
    else:
        method = "uncalibrated"
        params = {"method": method, "intercept": 0.0, "slope": 1.0}

    return {
        "selected_method": method,
        "params": params,
        "comparison": {
            "uncalibrated": {"brier_score": round(brier_uncal, 6), "ici": round(ici_uncal, 6)},
            "platt_sigmoid": {
                "valid_positive_slope": platt_valid,
                "intercept": round(intercept, 6),
                "slope": round(slope, 6),
                "brier_score": round(brier_platt, 6) if np.isfinite(brier_platt) else None,
                "ici": round(ici_platt, 6) if np.isfinite(ici_platt) else None,
            },
            "isotonic_benchmark": {
                "brier_score": round(brier_iso, 6),
                "ici": round(ici_iso, 6),
                "note": "Reported as benchmark; excluded from final deployment to avoid overfitting at low (~2.4%) prevalence.",
            },
        },
    }


def apply_calibrator(raw_probs: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    """Apply serialized calibration dictionary to raw predicted probabilities."""
    method = params.get("method", "uncalibrated")
    if method == "platt_sigmoid":
        return apply_platt_calibration(
            raw_probs,
            intercept=float(params["intercept"]),
            slope=float(params["slope"]),
        )
    return np.clip(np.asarray(raw_probs, dtype=float), 0.0, 1.0)


def save_skops_model(model: Any, path: Path | str) -> Path:
    """Serialize an estimator/pipeline safely using skops (never pickle)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    sio.dump(model, target)
    return target


def load_skops_model(path: Path | str) -> Any:
    """Load a skops model after restricting untrusted types to trusted sklearn/numpy namespaces."""
    target = Path(path)
    untrusted = sio.get_untrusted_types(file=target)
    allowed_prefixes = ("sklearn.", "numpy.", "scipy.", "builtins.")
    disallowed = [t for t in untrusted if not t.startswith(allowed_prefixes)]
    if disallowed:
        raise ValueError(f"Refusing to load untrusted skops types: {disallowed}")
    return sio.load(target, trusted=untrusted)
