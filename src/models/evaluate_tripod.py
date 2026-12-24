"""TRIPOD+AI (2024) & PROBAST+AI (2025) evaluation suite for competing-risk CVD models."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

import numpy as np
import pandas as pd
from lifelines.utils import concordance_index
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from statsmodels.nonparametric.smoothers_lowess import lowess

from src.baselines.prevent import calculate_prevent_raw
from src.core.constants import (
    BMI_PREVENT_RANGE,
    EGFR_PREVENT_RANGE,
    HDL_PREVENT_RANGE,
    SBP_RANGE,
    TC_PREVENT_RANGE,
)
from src.core.schemas import Tier2PatientInput


def _safe_logit(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return logit(np.clip(np.asarray(probs, dtype=float), eps, 1.0 - eps))


def compute_calibration_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    sample_weight: np.ndarray | None = None,
    n_curve_points: int = 20,
) -> dict[str, Any]:
    """Compute O:E ratio, CITL, calibration slope, Brier, ICI, and LOESS curve."""
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    w = np.asarray(sample_weight, dtype=float) if sample_weight is not None else np.ones(len(y))

    obs_sum = float(np.sum(w * y))
    exp_sum = float(np.sum(w * p))
    oe_ratio = float(obs_sum / exp_sum) if exp_sum > 0 else float("nan")

    # Calibration-in-the-large (intercept with slope fixed at 1)
    mean_obs = float(np.average(y, weights=w))
    mean_pred = float(np.average(p, weights=w))
    citl = float(_safe_logit(np.array([mean_obs]))[0] - _safe_logit(np.array([mean_pred]))[0])

    # Calibration slope via logistic regression on logit(p)
    cal_slope: float | None = None
    if len(np.unique(y)) == 2 and len(np.unique(p)) > 1:
        lr = LogisticRegression(C=1e4, solver="lbfgs", max_iter=1000)
        lr.fit(_safe_logit(p).reshape(-1, 1), y, sample_weight=w)
        cal_slope = round(float(lr.coef_[0, 0]), 4)

    brier = float(brier_score_loss(y, p, sample_weight=w))

    # LOESS flexible calibration curve & ICI
    if len(y) >= 25 and len(np.unique(p)) >= 5:
        smoothed = np.clip(lowess(y, p, frac=0.6, it=0, return_sorted=False), 0.0, 1.0)
        ici = float(np.average(np.abs(p - smoothed), weights=w))
        q_edges = np.unique(np.quantile(p, np.linspace(0.0, 1.0, n_curve_points + 1)))
        pred_pts: list[float] = []
        obs_pts: list[float] = []
        if len(q_edges) >= 3:
            for lo, hi in zip(q_edges[:-1], q_edges[1:], strict=True):
                mask = (p >= lo) & (p <= hi if hi == q_edges[-1] else p < hi)
                if mask.sum() > 0:
                    pred_pts.append(round(float(np.average(p[mask], weights=w[mask])), 5))
                    obs_pts.append(round(float(np.average(smoothed[mask], weights=w[mask])), 5))
    else:
        ici = float(abs(mean_obs - mean_pred))
        pred_pts = [round(mean_pred, 5)]
        obs_pts = [round(mean_obs, 5)]

    return {
        "n_evaluated": int(len(y)),
        "observed_events_weighted": round(obs_sum, 2),
        "expected_events_weighted": round(exp_sum, 2),
        "oe_ratio": round(oe_ratio, 4) if np.isfinite(oe_ratio) else None,
        "calibration_intercept_citl": round(citl, 4) if np.isfinite(citl) else None,
        "calibration_slope": cal_slope,
        "brier_score": round(brier, 6),
        "ici": round(ici, 6),
        "loess_curve": {"predicted": pred_pts, "observed": obs_pts},
    }


def compute_discrimination_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    sample_weight: np.ndarray | None = None,
    n_bootstrap: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute AUROC and AUPRC with non-parametric bootstrap 95% confidence intervals."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_prob, dtype=float)
    w = np.asarray(sample_weight, dtype=float) if sample_weight is not None else None

    if len(np.unique(y)) < 2:
        return {
            "auroc": None,
            "auroc_ci95": None,
            "auprc": None,
            "auprc_ci95": None,
        }

    auroc = float(roc_auc_score(y, p, sample_weight=w))
    auprc = float(average_precision_score(y, p, sample_weight=w))

    rng = np.random.default_rng(seed)
    n = len(y)
    boot_auc: list[float] = []
    boot_ap: list[float] = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        pb = p[idx]
        wb = w[idx] if w is not None else None
        boot_auc.append(float(roc_auc_score(yb, pb, sample_weight=wb)))
        boot_ap.append(float(average_precision_score(yb, pb, sample_weight=wb)))

    auc_ci = [round(float(np.quantile(boot_auc, 0.025)), 4), round(float(np.quantile(boot_auc, 0.975)), 4)] if boot_auc else None
    ap_ci = [round(float(np.quantile(boot_ap, 0.025)), 4), round(float(np.quantile(boot_ap, 0.975)), 4)] if boot_ap else None

    return {
        "auroc": round(auroc, 4),
        "auroc_ci95": auc_ci,
        "auprc": round(auprc, 4),
        "auprc_ci95": ap_ci,
    }


def compute_survival_c_index(
    followup_months: pd.Series | np.ndarray,
    event_code: pd.Series | np.ndarray,
    risk_scores: np.ndarray,
) -> float | None:
    """Compute competing-risk-aware Harrell's C-index (Fine-Gray risk-set convention).

    Non-CVD competing deaths (event_code == 3) are assigned time = max_time + 1 and censored,
    preventing them from being treated as censored before CVD risk horizon.
    """
    t = np.asarray(followup_months, dtype=float)
    ev = np.asarray(event_code, dtype=int)
    scores = np.asarray(risk_scores, dtype=float)
    if (ev == 1).sum() < 2:
        return None
    adj_t = t.copy()
    adj_t[ev == 3] = float(np.max(t)) + 1.0
    cvd_event = (ev == 1).astype(int)
    # Higher risk score corresponds to shorter survival time -> negate risk_scores
    c_val = concordance_index(event_times=adj_t, predicted_scores=-scores, event_observed=cvd_event)
    return round(float(c_val), 4)


def compute_decision_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: list[float] | None = None,
    sample_weight: np.ndarray | None = None,
) -> dict[str, list[float]]:
    """Compute Decision Curve Analysis Net Benefit across preventive thresholds (default 1%–10%)."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_prob, dtype=float)
    w = np.asarray(sample_weight, dtype=float) if sample_weight is not None else np.ones(len(y))
    n_w = float(np.sum(w))
    prevalence = float(np.sum(w * y) / n_w) if n_w > 0 else 0.0

    grid = thresholds or [round(x, 3) for x in np.linspace(0.01, 0.10, 19)]
    nb_model: list[float] = []
    nb_all: list[float] = []
    nb_none: list[float] = []

    for pt in grid:
        odds = pt / (1.0 - pt)
        pred_pos = p >= pt
        tp = float(np.sum(w * pred_pos * (y == 1)))
        fp = float(np.sum(w * pred_pos * (y == 0)))
        nb_model.append(round((tp / n_w) - (fp / n_w) * odds, 6))
        nb_all.append(round(prevalence - (1.0 - prevalence) * odds, 6))
        nb_none.append(0.0)

    return {
        "thresholds": grid,
        "net_benefit_model": nb_model,
        "net_benefit_treat_all": nb_all,
        "net_benefit_treat_none": nb_none,
    }


def evaluate_head_to_head_vs_prevent(
    df_eval: pd.DataFrame,
    y_true: np.ndarray,
    ml_probs: np.ndarray,
    sample_weight: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compare Tier 2 Fatal CVD ML ranking against AHA PREVENT 10-Yr Total CVD on eligible rows."""
    prevent_probs: list[float] = []
    keep_idx: list[int] = []

    for pos, (_, row) in enumerate(df_eval.iterrows()):
        try:
            tc = row.get("total_chol_mg_dl")
            hdl = row.get("hdl_chol_mg_dl")
            egfr = row.get("egfr_ckdepi2021")
            sbp = row.get("sbp_mmhg")
            dbp = row.get("dbp_mmhg")
            bmi = row.get("bmi_kg_m2")
            dm = row.get("diabetes_hx")
            smk = row.get("smoking_status")
            sex = row.get("sex")
            age = int(row.get("age_years"))
            if any(pd.isna(v) for v in (tc, hdl, egfr, sbp, dbp, bmi, dm, smk, sex)):
                continue
            if not (
                30 <= age <= 79
                and SBP_RANGE[0] <= float(sbp) <= SBP_RANGE[1]
                and TC_PREVENT_RANGE[0] <= float(tc) <= TC_PREVENT_RANGE[1]
                and HDL_PREVENT_RANGE[0] <= float(hdl) <= HDL_PREVENT_RANGE[1]
                and BMI_PREVENT_RANGE[0] <= float(bmi) <= BMI_PREVENT_RANGE[1]
                and EGFR_PREVENT_RANGE[0] <= float(egfr) <= EGFR_PREVENT_RANGE[1]
                and float(hdl) < float(tc)
                and float(dbp) < float(sbp)
            ):
                continue
            patient = Tier2PatientInput(
                age_years=age,
                sex=str(sex),
                sbp_mmhg=float(sbp),
                dbp_mmhg=float(dbp),
                bmi_kg_m2=float(bmi),
                smoking_status=str(smk),
                diabetes_hx=bool(int(dm)),
                bp_meds=bool(int(row["bp_meds"])) if pd.notna(row.get("bp_meds")) else False,
                total_chol_mg_dl=float(tc),
                hdl_chol_mg_dl=float(hdl),
                statin_use=bool(int(row["statin_use"])) if pd.notna(row.get("statin_use")) else False,
                egfr_ckdepi2021=float(egfr),
            )
            p_prev = calculate_prevent_raw(patient, variant="base", horizon_years=10, outcome="total_cvd")
            prevent_probs.append(p_prev)
            keep_idx.append(pos)
        except Exception:
            continue

    if len(keep_idx) < 20:
        return {"available": False, "n_compared": len(keep_idx)}

    idx = np.asarray(keep_idx, dtype=int)
    yk = np.asarray(y_true, dtype=int)[idx]
    wk = np.asarray(sample_weight, dtype=float)[idx] if sample_weight is not None else None
    pk_ml = np.asarray(ml_probs, dtype=float)[idx]
    pk_prev = np.asarray(prevent_probs, dtype=float)

    if len(np.unique(yk)) < 2:
        return {"available": False, "n_compared": len(keep_idx), "reason": "Single class in eligible subset"}

    return {
        "available": True,
        "n_compared": int(len(idx)),
        "events_in_subset": int(yk.sum()),
        "ml_fatal_cvd": {
            "auroc": round(float(roc_auc_score(yk, pk_ml, sample_weight=wk)), 4),
            "auprc": round(float(average_precision_score(yk, pk_ml, sample_weight=wk)), 4),
            "mean_predicted_pct": round(float(np.average(pk_ml, weights=wk) * 100.0), 2),
        },
        "aha_prevent_base_total_cvd": {
            "auroc": round(float(roc_auc_score(yk, pk_prev, sample_weight=wk)), 4),
            "auprc": round(float(average_precision_score(yk, pk_prev, sample_weight=wk)), 4),
            "mean_predicted_pct": round(float(np.average(pk_prev, weights=wk) * 100.0), 2),
        },
        "semantic_note": (
            "AHA PREVENT estimates 10-Yr TOTAL CVD (fatal + non-fatal), whereas ML estimates "
            "10-Yr FATAL CVD mortality only; compare discrimination (AUROC/AUPRC), not raw mean % directly."
        ),
    }


def evaluate_disaggregated_fairness(
    df_eval: pd.DataFrame,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    sample_weight: np.ndarray | None = None,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Audit AUROC, O:E calibration, and Brier across sex, age strata, and race/ethnicity."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_prob, dtype=float)
    w = np.asarray(sample_weight, dtype=float) if sample_weight is not None else np.ones(len(y))

    age = pd.to_numeric(df_eval["age_years"], errors="coerce")
    age_grp = np.where(age <= 49, "30-49", np.where(age <= 64, "50-64", "65-79"))

    dimensions: dict[str, np.ndarray] = {
        "sex": df_eval["sex"].astype(str).to_numpy(),
        "age_group": age_grp,
    }
    if "race_ethnicity" in df_eval.columns:
        dimensions["race_ethnicity"] = df_eval["race_ethnicity"].astype(str).to_numpy()

    report: dict[str, dict[str, dict[str, Any]]] = {}
    for dim_name, labels in dimensions.items():
        dim_res: dict[str, dict[str, Any]] = {}
        for grp in sorted(set(labels.tolist())):
            mask = labels == grp
            n_grp = int(mask.sum())
            if n_grp == 0:
                continue
            yg = y[mask]
            pg = p[mask]
            wg = w[mask]
            ev_sum = int(yg.sum())
            exp_sum = float(np.sum(wg * pg))
            obs_sum = float(np.sum(wg * yg))
            dim_res[grp] = {
                "n": n_grp,
                "events": ev_sum,
                "event_rate_pct": round(float(obs_sum / np.sum(wg) * 100.0), 3),
                "auroc": round(float(roc_auc_score(yg, pg, sample_weight=wg)), 4) if len(np.unique(yg)) == 2 else None,
                "oe_ratio": round(float(obs_sum / exp_sum), 4) if exp_sum > 0 else None,
                "brier_score": round(float(brier_score_loss(yg, pg, sample_weight=wg)), 6),
            }
        report[dim_name] = dim_res
    return report


def verify_clinical_monotonicity(
    predict_fn: Callable[[pd.DataFrame], np.ndarray],
    tier: Literal["tier1", "tier2"],
) -> dict[str, Any]:
    """Verify predicted risk never decreases under adverse clinical perturbations."""
    base_profiles = [
        {
            "age_years": 50,
            "sex": "male",
            "sbp_mmhg": 125.0,
            "dbp_mmhg": 80.0,
            "bmi_kg_m2": 25.0,
            "waist_cm": 90.0,
            "smoking_status": "never",
            "diabetes_hx": 0.0,
            "bp_meds": 0.0,
            "physical_activity": "moderate",
            "family_hx_early_cvd": 0.0,
            "total_chol_mg_dl": 195.0,
            "hdl_chol_mg_dl": 58.0,
            "hba1c_pct": 5.4,
            "egfr_ckdepi2021": 95.0,
            "statin_use": 0.0,
            "uacr_mg_g": 6.0,
        },
        {
            "age_years": 52,
            "sex": "female",
            "sbp_mmhg": 128.0,
            "dbp_mmhg": 82.0,
            "bmi_kg_m2": 26.0,
            "waist_cm": 84.0,
            "smoking_status": "never",
            "diabetes_hx": 0.0,
            "bp_meds": 0.0,
            "physical_activity": "moderate",
            "family_hx_early_cvd": 0.0,
            "total_chol_mg_dl": 200.0,
            "hdl_chol_mg_dl": 62.0,
            "hba1c_pct": 5.5,
            "egfr_ckdepi2021": 92.0,
            "statin_use": 0.0,
            "uacr_mg_g": 8.0,
        },
    ]

    perturbations: list[tuple[str, dict[str, Any]]] = [
        ("age_plus_10", {"age_years": lambda x: x + 10}),
        ("sbp_plus_30", {"sbp_mmhg": lambda x: x + 30.0}),
        ("smoking_current", {"smoking_status": lambda _: "current"}),
        ("diabetes_yes", {"diabetes_hx": lambda _: 1.0}),
    ]
    if tier == "tier2":
        perturbations.extend(
            [
                ("hdl_minus_20", {"hdl_chol_mg_dl": lambda x: x - 20.0}),
                ("egfr_minus_35", {"egfr_ckdepi2021": lambda x: x - 35.0}),
            ]
        )

    tol = 1e-9
    checks: dict[str, dict[str, Any]] = {}
    all_passed = True
    for pert_name, updates in perturbations:
        deltas: list[float] = []
        passed = True
        for prof in base_profiles:
            df_base = pd.DataFrame([prof])
            mod = dict(prof)
            for k, fn in updates.items():
                mod[k] = fn(mod[k])
            df_mod = pd.DataFrame([mod])
            p0 = float(predict_fn(df_base)[0])
            p1 = float(predict_fn(df_mod)[0])
            delta = p1 - p0
            deltas.append(round(delta, 6))
            if delta < -tol:
                passed = False
        checks[pert_name] = {"passed": passed, "deltas": deltas}
        if not passed:
            all_passed = False

    return {"passed": all_passed, "checks": checks}


def logit_summary_note(intercept: float, slope: float) -> str:
    """Helper note formatting calibration transform."""
    sample = round(float(expit(intercept + slope * _safe_logit(np.array([0.05]))[0]) * 100.0), 2)
    return f"Platt(a={intercept:.4f}, b={slope:.4f}); raw 5.0% -> {sample:.2f}%."
