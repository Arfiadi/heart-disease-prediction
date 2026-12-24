"""Offline-safe unit tests for competing-risk IPCW targets, skops persistence, TRIPOD+AI, and monotonicity."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.models.calibration import (
    apply_calibrator,
    fit_oof_calibrator,
    load_skops_model,
    save_skops_model,
)
from src.models.competing_risk import (
    build_ipcw_hgb_monotonic_pipeline,
    build_ipcw_logistic_pipeline,
    compute_ipcw_10yr_targets,
    get_tier_feature_columns,
)
from src.models.evaluate_tripod import (
    compute_calibration_metrics,
    compute_decision_curve,
    compute_discrimination_metrics,
    compute_survival_c_index,
    evaluate_disaggregated_fairness,
    verify_clinical_monotonicity,
)


def _make_synthetic_survival_df(n: int = 360, seed: int = 123) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = rng.integers(30, 79, size=n)
    sex = rng.choice(["male", "female"], size=n)
    sbp = rng.normal(132, 18, size=n).clip(95, 195)
    dbp = (sbp - rng.uniform(35, 55, size=n)).clip(55, 115)
    bmi = rng.normal(27, 5, size=n).clip(18.5, 40)
    waist = rng.normal(92, 12, size=n).clip(65, 135)
    smk = rng.choice(["never", "former", "current"], size=n, p=[0.5, 0.25, 0.25])
    dm = rng.binomial(1, 0.15, size=n).astype(float)
    hdl = rng.normal(52, 12, size=n).clip(22, 95)
    egfr = np.clip(112 - 0.5 * (age - 30) + rng.normal(0, 10, size=n), 25, 130)
    hba1c = np.clip(5.3 + 1.8 * dm + rng.normal(0, 0.4, size=n), 4.5, 12.0)
    uacr = rng.lognormal(2.0, 0.8, size=n)

    logit = (
        0.09 * (age - 55)
        + 0.04 * (sbp - 130)
        + 1.0 * (smk == "current").astype(float)
        + 1.1 * dm
        - 0.03 * (hdl - 50)
        - 0.025 * (egfr - 85)
        - 2.1
    )
    p = 1.0 / (1.0 + np.exp(-logit))
    cvd = rng.binomial(1, p)
    comp = np.where(cvd == 0, rng.binomial(1, 0.08, size=n), 0)
    ev = np.where(cvd == 1, 1, np.where(comp == 1, 3, 0))
    fu = np.where(ev == 0, rng.uniform(125, 180, size=n), rng.uniform(12, 115, size=n))

    return pd.DataFrame(
        {
            "age_years": age,
            "sex": sex,
            "sbp_mmhg": sbp,
            "dbp_mmhg": dbp,
            "bmi_kg_m2": bmi,
            "waist_cm": waist,
            "smoking_status": smk,
            "diabetes_hx": dm,
            "bp_meds": rng.binomial(1, 0.25, size=n).astype(float),
            "physical_activity": rng.choice(["high", "moderate", "low", "sedentary"], size=n),
            "family_hx_early_cvd": rng.binomial(1, 0.1, size=n).astype(float),
            "total_chol_mg_dl": rng.normal(205, 32, size=n).clip(130, 320),
            "hdl_chol_mg_dl": hdl,
            "hba1c_pct": hba1c,
            "egfr_ckdepi2021": egfr,
            "statin_use": rng.binomial(1, 0.15, size=n).astype(float),
            "uacr_mg_g": uacr,
            "race_ethnicity": rng.choice(["non_hispanic_white", "non_hispanic_asian", "non_hispanic_black"], size=n),
            "followup_months": fu,
            "event_code": ev,
        }
    )


def test_ipcw_competing_risk_target_coding() -> None:
    fu = np.array([40.0, 50.0, 60.0, 140.0, 150.0, 180.0])
    ev = np.array([1, 3, 0, 0, 1, 3])
    y, w, inc = compute_ipcw_10yr_targets(fu, ev, horizon_months=120.0)
    # Row 0: CVD before 120m -> y=1, included
    assert y[0] == 1 and inc[0] and w[0] >= 1.0
    # Row 1: competing non-CVD death before 120m -> y=0, included
    assert y[1] == 0 and inc[1] and w[1] >= 1.0
    # Row 2: administratively censored before 120m -> excluded
    assert not inc[2] and w[2] == 0.0
    # Rows 3-5: event-free at 120m -> y=0, included
    assert list(y[3:]) == [0, 0, 0]
    assert bool(inc[3:].all())
    assert bool((w[3:] >= 1.0).all())


@pytest.mark.parametrize("tier", ["tier1", "tier2"])
@pytest.mark.parametrize("builder", [build_ipcw_logistic_pipeline, build_ipcw_hgb_monotonic_pipeline])
def test_pipeline_fit_calibrate_skops_roundtrip_and_monotonicity(
    tmp_path: Path,
    tier: str,
    builder,
) -> None:
    df = _make_synthetic_survival_df(420)
    feat_cols = get_tier_feature_columns(tier)
    y, w, inc = compute_ipcw_10yr_targets(df["followup_months"], df["event_code"])
    df_fit = df.loc[inc].reset_index(drop=True)
    y_fit = y[inc]
    w_fit = w[inc]

    pipe = builder(tier)
    pipe.fit(df_fit[feat_cols], y_fit, classifier__sample_weight=w_fit)
    raw_p = pipe.predict_proba(df_fit[feat_cols])[:, 1]

    cal = fit_oof_calibrator(raw_p, y_fit, sample_weight=w_fit)
    assert cal["selected_method"] in {"platt_sigmoid", "uncalibrated"}
    cal_p = apply_calibrator(raw_p, cal["params"])
    assert np.all((cal_p >= 0.0) & (cal_p <= 1.0))

    # Safe skops round-trip (zero pickle)
    out = tmp_path / f"{tier}_{builder.__name__}.skops"
    save_skops_model(pipe, out)
    reloaded = load_skops_model(out)
    assert np.allclose(reloaded.predict_proba(df_fit[feat_cols])[:, 1], raw_p)

    # Monotonicity check for HGB constrained model (guaranteed by monotonic_cst)
    if builder is build_ipcw_hgb_monotonic_pipeline:
        mono = verify_clinical_monotonicity(
            lambda x: apply_calibrator(reloaded.predict_proba(x[feat_cols])[:, 1], cal["params"]),
            tier=tier,
        )
        assert mono["passed"] is True, f"Monotonicity failed: {mono}"


def test_tripod_metrics_and_fairness() -> None:
    df = _make_synthetic_survival_df(250, seed=99)
    y, w, inc = compute_ipcw_10yr_targets(df["followup_months"], df["event_code"])
    df_e = df.loc[inc].reset_index(drop=True)
    ye, we = y[inc], w[inc]

    pipe = build_ipcw_logistic_pipeline("tier2")
    cols = get_tier_feature_columns("tier2")
    pipe.fit(df_e[cols], ye, classifier__sample_weight=we)
    p = pipe.predict_proba(df_e[cols])[:, 1]

    cal = compute_calibration_metrics(ye, p, sample_weight=we)
    assert cal["oe_ratio"] is not None and cal["brier_score"] >= 0.0 and cal["ici"] >= 0.0
    assert len(cal["loess_curve"]["predicted"]) >= 2

    disc = compute_discrimination_metrics(ye, p, sample_weight=we, n_bootstrap=50)
    assert disc["auroc"] is not None and 0.5 <= disc["auroc"] <= 1.0
    assert disc["auroc_ci95"] is not None

    c_idx = compute_survival_c_index(df["followup_months"], df["event_code"], pipe.predict_proba(df[cols])[:, 1])
    assert c_idx is not None and 0.5 <= c_idx <= 1.0

    dca = compute_decision_curve(ye, p, sample_weight=we)
    assert len(dca["thresholds"]) == len(dca["net_benefit_model"]) == 19

    fair = evaluate_disaggregated_fairness(df_e, ye, p, sample_weight=we)
    assert {"sex", "age_group", "race_ethnicity"}.issubset(fair.keys())
    assert "non_hispanic_asian" in fair["race_ethnicity"]


def test_real_model_card_and_skops_artifacts_if_present() -> None:
    card_path = Path("artifacts/model_card.json")
    if not card_path.exists():
        pytest.skip("model_card.json not generated in this environment")
    card = json.loads(card_path.read_text(encoding="utf-8"))
    assert card["outcome_type"] == "10y_fatal_cvd_mortality"
    assert "NOT Total CVD" in card["outcome_label"]
    for tier in ("tier1", "tier2"):
        rep = card["tiers"][tier]
        model = load_skops_model(rep["artifact_path"])
        assert hasattr(model, "predict_proba")
        assert rep["monotonicity_audit"]["passed"] is True
        assert rep["temporal_holdout_2007_2010"]["discrimination"]["auroc"] is not None
        assert rep["temporal_holdout_2007_2010"]["calibration"]["oe_ratio"] is not None
    assert card["tiers"]["tier2"]["head_to_head_vs_prevent"]["available"] is True
