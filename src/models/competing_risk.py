"""Competing-risk IPCW targets and leak-free scikit-learn / cause-specific Cox model builders."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

ModelTier = Literal["tier1", "tier2"]

TIER1_NUMERIC_FEATURES: tuple[str, ...] = (
    "age_years",
    "sbp_mmhg",
    "dbp_mmhg",
    "bmi_kg_m2",
    "waist_cm",
    "diabetes_hx",
    "bp_meds",
    "family_hx_early_cvd",
)
TIER2_EXTRA_NUMERIC_FEATURES: tuple[str, ...] = (
    "total_chol_mg_dl",
    "hdl_chol_mg_dl",
    "hba1c_pct",
    "egfr_ckdepi2021",
    "statin_use",
    "uacr_mg_g",
)
CATEGORICAL_FEATURES: tuple[str, ...] = (
    "sex",
    "smoking_status",
    "physical_activity",
)
CATEGORICAL_ORDER: list[list[str]] = [
    ["female", "male"],
    ["never", "former", "current"],
    ["high", "moderate", "low", "sedentary"],
]


def get_numeric_features(tier: ModelTier) -> list[str]:
    if tier == "tier1":
        return list(TIER1_NUMERIC_FEATURES)
    if tier == "tier2":
        return list(TIER1_NUMERIC_FEATURES + TIER2_EXTRA_NUMERIC_FEATURES)
    raise ValueError(f"Unsupported tier: {tier!r}")


def get_tier_feature_columns(tier: ModelTier) -> list[str]:
    return get_numeric_features(tier) + list(CATEGORICAL_FEATURES)


def get_monotonic_constraints(tier: ModelTier) -> list[int]:
    """Return monotonic constraint vector aligned with build_tier_preprocessor() output."""
    num_constraints: dict[str, int] = {
        "age_years": 1,
        "sbp_mmhg": 1,
        "dbp_mmhg": 0,
        "bmi_kg_m2": 0,
        "waist_cm": 0,
        "diabetes_hx": 1,
        "bp_meds": 0,
        "family_hx_early_cvd": 0,
        "total_chol_mg_dl": 0,
        "hdl_chol_mg_dl": -1,
        "hba1c_pct": 1,
        "egfr_ckdepi2021": -1,
        "statin_use": 0,
        "uacr_mg_g": 1,
    }
    # Categorical order: sex [female, male]=0; smoking [never, former, current]=+1;
    # activity [high, moderate, low, sedentary]=+1 (lower activity -> >= risk).
    cat_constraints = [0, 1, 1]
    return [num_constraints[col] for col in get_numeric_features(tier)] + cat_constraints


def compute_ipcw_10yr_targets(
    followup_months: pd.Series | np.ndarray,
    event_code: pd.Series | np.ndarray,
    horizon_months: float = 120.0,
    min_g: float = 0.05,
    max_weight: float = 10.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute competing-risk IPCW binary targets at horizon_months.

    Event coding:
    - event_code == 1 & t <= horizon -> y = 1 (fatal CVD), included, w = 1 / G(t)
    - event_code == 3 & t <= horizon -> y = 0 (competing non-CVD death), included, w = 1 / G(t)
    - t >= horizon                   -> y = 0 (event-free at horizon), included, w = 1 / G(horizon)
    - event_code == 0 & t < horizon  -> excluded (administratively censored before horizon), w = 0
    """
    t = np.asarray(followup_months, dtype=float)
    ev = np.asarray(event_code, dtype=int)
    n = len(t)

    # Fit Kaplan-Meier censoring distribution G(t) = P(C > t)
    censor_observed = (ev == 0).astype(int)
    kmf = KaplanMeierFitter()
    if censor_observed.sum() == 0:
        g_horizon = 1.0
        g_times = np.ones(n, dtype=float)
    else:
        kmf.fit(durations=t, event_observed=censor_observed)
        # Left-limit G(t-) approximation via predict on t clipped at small epsilon
        eval_t = np.maximum(t - 1e-6, 0.0)
        g_times = np.asarray(kmf.predict(eval_t), dtype=float)
        g_horizon = float(kmf.predict(horizon_months))

    g_times = np.clip(g_times, min_g, 1.0)
    g_horizon = float(np.clip(g_horizon, min_g, 1.0))

    y_binary = np.zeros(n, dtype=int)
    weights = np.zeros(n, dtype=float)
    included = np.zeros(n, dtype=bool)

    cvd_by_h = (ev == 1) & (t <= horizon_months)
    noncvd_by_h = (ev == 3) & (t <= horizon_months)
    event_free_past_h = (t >= horizon_months) & ~(cvd_by_h | noncvd_by_h)

    y_binary[cvd_by_h] = 1
    weights[cvd_by_h] = 1.0 / g_times[cvd_by_h]
    included[cvd_by_h] = True

    y_binary[noncvd_by_h] = 0
    weights[noncvd_by_h] = 1.0 / g_times[noncvd_by_h]
    included[noncvd_by_h] = True

    y_binary[event_free_past_h] = 0
    weights[event_free_past_h] = 1.0 / g_horizon
    included[event_free_past_h] = True

    weights = np.clip(weights, 0.0, max_weight)
    weights[~included] = 0.0
    return y_binary, weights, included


def build_tier_preprocessor(tier: ModelTier, scale_numeric: bool) -> ColumnTransformer:
    """Build atomic sklearn ColumnTransformer using pure standard transformers (skops-safe)."""
    num_steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "encoder",
            OrdinalEncoder(
                categories=CATEGORICAL_ORDER,
                handle_unknown="use_encoded_value",
                unknown_value=-1,
            ),
        ),
    ]
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), get_numeric_features(tier)),
            ("cat", Pipeline(cat_steps), list(CATEGORICAL_FEATURES)),
        ],
        remainder="drop",
    )


def build_ipcw_logistic_pipeline(tier: ModelTier, c_reg: float = 0.25) -> Pipeline:
    """Build interpretable L2-regularized Logistic Regression pipeline."""
    return Pipeline(
        steps=[
            ("preprocessor", build_tier_preprocessor(tier=tier, scale_numeric=True)),
            (
                "classifier",
                LogisticRegression(C=c_reg, max_iter=1000, solver="lbfgs", random_state=42),
            ),
        ]
    )


def build_ipcw_hgb_monotonic_pipeline(tier: ModelTier) -> Pipeline:
    """Build clinically monotonic HistGradientBoostingClassifier pipeline."""
    return Pipeline(
        steps=[
            ("preprocessor", build_tier_preprocessor(tier=tier, scale_numeric=False)),
            (
                "classifier",
                HistGradientBoostingClassifier(
                    max_depth=3,
                    min_samples_leaf=50,
                    l2_regularization=5.0,
                    learning_rate=0.05,
                    max_iter=200,
                    monotonic_cst=get_monotonic_constraints(tier),
                    random_state=42,
                ),
            ),
        ]
    )


def fit_and_predict_cause_specific_cox(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    tier: ModelTier,
    horizon_months: float = 120.0,
    penalizer: float = 0.1,
) -> np.ndarray:
    """Fit cause-specific Cox PH models (CVD vs competing non-CVD) and predict exact CIF(horizon).

    Uses discrete Aalen-Johansen integration:
    CIF_1(H) = sum_{t_k <= H} S_overall(t_{k-1}) * h_1(t_k)
    """
    feat_cols = get_tier_feature_columns(tier)
    prep = build_tier_preprocessor(tier=tier, scale_numeric=True)
    x_tr = prep.fit_transform(train_df[feat_cols])
    x_ev = prep.transform(eval_df[feat_cols])

    proc_names = [f"f{i}" for i in range(x_tr.shape[1])]
    df_tr_base = pd.DataFrame(x_tr, columns=proc_names)
    df_tr_base["T"] = np.asarray(train_df["followup_months"], dtype=float)
    ev_arr = np.asarray(train_df["event_code"], dtype=int)

    df_ev = pd.DataFrame(x_ev, columns=proc_names)

    # Cause 1: Fatal CVD
    df_c1 = df_tr_base.copy()
    df_c1["E"] = (ev_arr == 1).astype(int)
    cph1 = CoxPHFitter(penalizer=penalizer)
    cph1.fit(df_c1, duration_col="T", event_col="E")

    # Cause 3: Competing Non-CVD Death
    has_competing = int((ev_arr == 3).sum()) >= 5
    cph3: CoxPHFitter | None = None
    if has_competing:
        df_c3 = df_tr_base.copy()
        df_c3["E"] = (ev_arr == 3).astype(int)
        cph3 = CoxPHFitter(penalizer=penalizer)
        cph3.fit(df_c3, duration_col="T", event_col="E")

    # Common time grid up to horizon
    h1_base = cph1.baseline_cumulative_hazard_
    t_grid = np.sort(
        np.unique(
            np.concatenate(
                [
                    h1_base.index.to_numpy(dtype=float),
                    cph3.baseline_cumulative_hazard_.index.to_numpy(dtype=float)
                    if cph3 is not None
                    else np.array([], dtype=float),
                ]
            )
        )
    )
    t_grid = t_grid[t_grid <= horizon_months]
    if len(t_grid) == 0:
        return np.zeros(len(eval_df), dtype=float)

    def _interp_cumhaz(cph: CoxPHFitter, grid: np.ndarray) -> np.ndarray:
        idx = cph.baseline_cumulative_hazard_.index.to_numpy(dtype=float)
        vals = cph.baseline_cumulative_hazard_.iloc[:, 0].to_numpy(dtype=float)
        pos = np.searchsorted(idx, grid, side="right") - 1
        out = np.zeros(len(grid), dtype=float)
        valid = pos >= 0
        out[valid] = vals[pos[valid]]
        return out

    bh1 = _interp_cumhaz(cph1, t_grid)
    dh1 = np.diff(bh1, prepend=0.0)
    hr1 = np.asarray(cph1.predict_partial_hazard(df_ev), dtype=float)

    if cph3 is not None:
        bh3 = _interp_cumhaz(cph3, t_grid)
        hr3 = np.asarray(cph3.predict_partial_hazard(df_ev), dtype=float)
    else:
        bh3 = np.zeros_like(t_grid)
        hr3 = np.zeros(len(eval_df), dtype=float)

    # Vectorized discrete CIF integration: (n_eval, n_times)
    # Use previous-step overall survival S(t_{k-1}) = exp(-(H1(t_{k-1}) + H3(t_{k-1})))
    bh1_prev = np.concatenate(([0.0], bh1[:-1]))
    bh3_prev = np.concatenate(([0.0], bh3[:-1]))

    # Chunk evaluation rows to keep memory bounded
    cif_out = np.zeros(len(eval_df), dtype=float)
    chunk_size = 512
    for start in range(0, len(eval_df), chunk_size):
        end = min(start + chunk_size, len(eval_df))
        cum_prev = np.outer(hr1[start:end], bh1_prev) + np.outer(hr3[start:end], bh3_prev)
        surv_prev = np.exp(-cum_prev)
        inc_h1 = np.outer(hr1[start:end], dh1)
        cif_out[start:end] = np.sum(surv_prev * inc_h1, axis=1)

    return np.clip(cif_out, 0.0, 1.0)
