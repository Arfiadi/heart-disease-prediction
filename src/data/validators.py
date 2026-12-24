"""Schema validation and DAC-3 physiological directionality audits for canonical cohorts."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.core.constants import AGE_10YR_RANGE, BANNED_DOWNSTREAM_FEATURES
from src.data.base_adapter import SURVIVAL_COLUMNS, TIER1_ML_FEATURES

REQUIRED_CORE_TIER2_COLUMNS: tuple[str, ...] = (
    "total_chol_mg_dl",
    "hdl_chol_mg_dl",
    "hba1c_pct",
    "egfr_ckdepi2021",
    "statin_use",
)

ALLOWED_SEX = {"male", "female"}
ALLOWED_SMOKING = {"never", "former", "current"}
ALLOWED_ACTIVITY = {"sedentary", "low", "moderate", "high"}
ALLOWED_EVENT_CODES = {0, 1, 2, 3}


def validate_canonical_schema(
    df: pd.DataFrame,
    require_survival: bool = True,
) -> dict[str, Any]:
    """Validate canonical schema integrity, deduplication, and zero banned downstream features."""
    if df.empty:
        raise ValueError("Canonical DataFrame must not be empty")

    # Reject banned downstream diagnostic features (e.g., ca, thal, oldpeak, ccta_*)
    banned_found = sorted(
        col
        for col in df.columns
        if col.lower() in BANNED_DOWNSTREAM_FEATURES or col.lower().startswith("ccta_")
    )
    if banned_found:
        raise ValueError(
            f"Banned downstream diagnostic features detected in primary-prevention cohort: {banned_found}"
        )

    required_cols = (
        ["record_id", "cohort_source", "cycle_id"]
        + list(TIER1_ML_FEATURES)
        + list(REQUIRED_CORE_TIER2_COLUMNS)
    )
    if require_survival:
        required_cols.extend(SURVIVAL_COLUMNS)

    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required canonical columns: {missing_cols}")

    if df["record_id"].isna().any():
        raise ValueError("record_id contains null values")
    if not df["record_id"].is_unique:
        n_dups = int(df["record_id"].duplicated().sum())
        raise ValueError(f"record_id is not unique ({n_dups} duplicate rows found)")

    min_age, max_age = AGE_10YR_RANGE
    ages = pd.to_numeric(df["age_years"], errors="coerce")
    if ages.isna().any() or (ages < min_age).any() or (ages > max_age).any():
        raise ValueError(f"age_years must be non-null and strictly within [{min_age}, {max_age}]")

    sex_vals = set(df["sex"].dropna().unique())
    invalid_sex = sex_vals - ALLOWED_SEX
    if invalid_sex:
        raise ValueError(f"Invalid sex values: {sorted(invalid_sex)}")

    smk_vals = set(df["smoking_status"].dropna().unique())
    invalid_smk = smk_vals - ALLOWED_SMOKING
    if invalid_smk:
        raise ValueError(f"Invalid smoking_status values: {sorted(invalid_smk)}")

    act_vals = set(df["physical_activity"].dropna().unique())
    invalid_act = act_vals - ALLOWED_ACTIVITY
    if invalid_act:
        raise ValueError(f"Invalid physical_activity values: {sorted(invalid_act)}")

    if require_survival:
        fu = pd.to_numeric(df["followup_months"], errors="coerce")
        if fu.isna().any() or (fu < 0).any():
            raise ValueError("followup_months must be non-null and >= 0")
        ev = pd.to_numeric(df["event_code"], errors="coerce")
        if ev.isna().any():
            raise ValueError("event_code contains null values")
        invalid_ev = set(ev.astype(int).unique()) - ALLOWED_EVENT_CODES
        if invalid_ev:
            raise ValueError(f"Invalid event_code values: {sorted(invalid_ev)}")

    missing_rates = {
        col: round(float(df[col].isna().mean()), 4)
        for col in list(TIER1_ML_FEATURES) + list(REQUIRED_CORE_TIER2_COLUMNS)
        if col in df.columns
    }

    return {
        "passed": True,
        "n_rows": int(len(df)),
        "n_unique_ids": int(df["record_id"].nunique()),
        "require_survival": require_survival,
        "missing_rates": missing_rates,
    }


def run_dac3_directionality_audit(
    df: pd.DataFrame,
    horizon_months: float = 120.0,
) -> dict[str, Any]:
    """Audit physiological direction of association against fatal CVD (event_code == 1).

    Expected positive (+): age_years, sbp_mmhg, smoking_current, diabetes_hx.
    Expected negative (-): hdl_chol_mg_dl, egfr_ckdepi2021.
    """
    ev = pd.to_numeric(df["event_code"], errors="coerce")
    fu = pd.to_numeric(df["followup_months"], errors="coerce")

    eligible_mask = ((ev.isin([1, 3])) & (fu <= horizon_months)) | (fu >= horizon_months)
    if int(eligible_mask.sum()) >= 20 and int(((ev == 1) & (fu <= horizon_months) & eligible_mask).sum()) >= 2:
        sub = df.loc[eligible_mask].copy()
        y = ((pd.to_numeric(sub["event_code"]) == 1) & (pd.to_numeric(sub["followup_months"]) <= horizon_months)).astype(int)
        scope = f"horizon_{int(horizon_months)}m"
    else:
        sub = df.copy()
        y = (pd.to_numeric(sub["event_code"]) == 1).astype(int)
        scope = "all_followup_fallback"

    if y.nunique() < 2:
        return {
            "passed": False,
            "scope": scope,
            "n_evaluated": int(len(sub)),
            "n_events": int(y.sum()),
            "reason": "Insufficient event variation to audit directionality",
            "checks": {},
        }

    feature_specs: list[tuple[str, pd.Series, int]] = [
        ("age_years", pd.to_numeric(sub["age_years"], errors="coerce"), 1),
        ("sbp_mmhg", pd.to_numeric(sub["sbp_mmhg"], errors="coerce"), 1),
        ("smoking_current", (sub["smoking_status"] == "current").astype(float).where(sub["smoking_status"].notna(), np.nan), 1),
        ("diabetes_hx", pd.to_numeric(sub["diabetes_hx"], errors="coerce"), 1),
        ("hdl_chol_mg_dl", pd.to_numeric(sub["hdl_chol_mg_dl"], errors="coerce"), -1),
        ("egfr_ckdepi2021", pd.to_numeric(sub["egfr_ckdepi2021"], errors="coerce"), -1),
    ]

    checks: dict[str, dict[str, Any]] = {}
    all_passed = True
    for name, series, expected_sign in feature_specs:
        valid = series.notna() & y.notna()
        s_val = series.loc[valid]
        y_val = y.loc[valid]
        if len(s_val) < 5 or s_val.nunique() < 2 or y_val.nunique() < 2:
            checks[name] = {
                "expected": "positive" if expected_sign > 0 else "negative",
                "spearman_r": None,
                "mean_event": None,
                "mean_nonevent": None,
                "passed": False,
                "note": "Insufficient non-null variance",
            }
            all_passed = False
            continue

        corr_val = spearmanr(s_val, y_val).statistic
        r = float(corr_val) if np.isfinite(corr_val) else 0.0
        mean_ev = float(s_val.loc[y_val == 1].mean())
        mean_no = float(s_val.loc[y_val == 0].mean())
        passed = (r > 0 and mean_ev > mean_no) if expected_sign > 0 else (r < 0 and mean_ev < mean_no)
        checks[name] = {
            "expected": "positive" if expected_sign > 0 else "negative",
            "spearman_r": round(r, 5),
            "mean_event": round(mean_ev, 4),
            "mean_nonevent": round(mean_no, 4),
            "passed": bool(passed),
        }
        if not passed:
            all_passed = False

    return {
        "passed": all_passed,
        "scope": scope,
        "n_evaluated": int(len(sub)),
        "n_events": int(y.sum()),
        "checks": checks,
    }
