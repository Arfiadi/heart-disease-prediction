"""End-to-end training & TRIPOD+AI evaluation CLI for CDSS v2.0 Fatal CVD ML layer."""

from __future__ import annotations

import argparse
import json
import platform
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import lifelines
import mlflow
import numpy as np
import pandas as pd
import sklearn
import skops
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.data.base_adapter import file_sha256
from src.models.calibration import apply_calibrator, fit_oof_calibrator, save_skops_model
from src.models.competing_risk import (
    ModelTier,
    build_ipcw_hgb_monotonic_pipeline,
    build_ipcw_logistic_pipeline,
    compute_ipcw_10yr_targets,
    fit_and_predict_cause_specific_cox,
    get_tier_feature_columns,
)
from src.models.evaluate_tripod import (
    compute_calibration_metrics,
    compute_decision_curve,
    compute_discrimination_metrics,
    compute_survival_c_index,
    evaluate_disaggregated_fairness,
    evaluate_head_to_head_vs_prevent,
    verify_clinical_monotonicity,
)

TRAIN_TEMPORAL_CYCLES = ("1999-2000", "2001-2002", "2003-2004", "2005-2006")
HOLDOUT_10YR_CYCLES = ("2007-2008", "2009-2010")
FINAL_TRAIN_CYCLES = ("1999-2000", "2001-2002", "2003-2004", "2005-2006", "2007-2008")
HOLDOUT_5YR_CYCLES = ("2011-2012", "2013-2014")
SURVIVAL_MODERN_CYCLES = ("2011-2012", "2013-2014", "2015-2016", "2017-2018")


def _build_candidate_pipeline(name: str, tier: ModelTier):
    if name == "ipcw_logistic":
        return build_ipcw_logistic_pipeline(tier=tier, c_reg=0.25)
    if name == "ipcw_hgb_monotonic":
        return build_ipcw_hgb_monotonic_pipeline(tier=tier)
    raise ValueError(f"Unknown sklearn candidate: {name!r}")


def _oof_calibrate_pipeline(
    df_train: pd.DataFrame,
    y_train: np.ndarray,
    w_train: np.ndarray,
    model_name: str,
    tier: ModelTier,
    n_splits: int = 5,
) -> dict[str, Any]:
    feat_cols = get_tier_feature_columns(tier)
    x_df = df_train[feat_cols].reset_index(drop=True)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof_probs = np.zeros(len(x_df), dtype=float)
    for tr_idx, va_idx in skf.split(x_df, y_train):
        pipe = _build_candidate_pipeline(model_name, tier)
        pipe.fit(x_df.iloc[tr_idx], y_train[tr_idx], classifier__sample_weight=w_train[tr_idx])
        oof_probs[va_idx] = pipe.predict_proba(x_df.iloc[va_idx])[:, 1]
    return fit_oof_calibrator(oof_probs=oof_probs, y_true=y_train, sample_weight=w_train)


def _train_and_evaluate_tier(
    df: pd.DataFrame,
    tier: ModelTier,
    artifacts_dir: Path,
    n_bootstrap: int = 1000,
) -> dict[str, Any]:
    feat_cols = get_tier_feature_columns(tier)

    # 1. Temporal holdout: train 1999-2006 -> validate 10-yr IPCW on 2007-2010
    df_tr_t = df.loc[df["cycle_id"].isin(TRAIN_TEMPORAL_CYCLES)].reset_index(drop=True)
    y_tr_t, w_tr_t, m_tr_t = compute_ipcw_10yr_targets(
        df_tr_t["followup_months"], df_tr_t["event_code"], horizon_months=120.0
    )
    df_tr_fit = df_tr_t.loc[m_tr_t].reset_index(drop=True)
    y_fit = y_tr_t[m_tr_t]
    w_fit = w_tr_t[m_tr_t]

    df_ho_t = df.loc[df["cycle_id"].isin(HOLDOUT_10YR_CYCLES)].reset_index(drop=True)
    y_ho_t, w_ho_t, m_ho_t = compute_ipcw_10yr_targets(
        df_ho_t["followup_months"], df_ho_t["event_code"], horizon_months=120.0
    )
    df_ho_eval = df_ho_t.loc[m_ho_t].reset_index(drop=True)
    y_eval = y_ho_t[m_ho_t]
    w_eval = w_ho_t[m_ho_t]

    candidate_comparison: dict[str, dict[str, Any]] = {}
    candidate_preds: dict[str, np.ndarray] = {}
    candidate_cal: dict[str, dict[str, Any]] = {}

    # Candidate A: Cause-Specific Cox PH CIF benchmark
    cox_preds = fit_and_predict_cause_specific_cox(df_tr_t, df_ho_eval, tier=tier, horizon_months=120.0)
    cox_cal_metrics = compute_calibration_metrics(y_eval, cox_preds, sample_weight=w_eval)
    cox_auc = float(roc_auc_score(y_eval, cox_preds, sample_weight=w_eval))
    candidate_comparison["cause_specific_cox_cif"] = {
        "deployable_skops": False,
        "auroc": round(cox_auc, 4),
        "brier_score": cox_cal_metrics["brier_score"],
        "ici": cox_cal_metrics["ici"],
        "oe_ratio": cox_cal_metrics["oe_ratio"],
        "calibration_slope": cox_cal_metrics["calibration_slope"],
    }

    # Candidates B & C: Deployable sklearn pipelines with OOF Platt calibration
    sklearn_candidates = ("ipcw_logistic", "ipcw_hgb_monotonic")
    for name in sklearn_candidates:
        cal_report = _oof_calibrate_pipeline(df_tr_fit, y_fit, w_fit, model_name=name, tier=tier)
        pipe = _build_candidate_pipeline(name, tier)
        pipe.fit(df_tr_fit[feat_cols], y_fit, classifier__sample_weight=w_fit)
        raw_p = pipe.predict_proba(df_ho_eval[feat_cols])[:, 1]
        cal_p = apply_calibrator(raw_p, cal_report["params"])
        cal_m = compute_calibration_metrics(y_eval, cal_p, sample_weight=w_eval)
        auc_m = float(roc_auc_score(y_eval, cal_p, sample_weight=w_eval))
        mono = verify_clinical_monotonicity(
            lambda x, _p=pipe, _c=cal_report["params"]: apply_calibrator(_p.predict_proba(x[feat_cols])[:, 1], _c),
            tier=tier,
        )
        candidate_comparison[name] = {
            "deployable_skops": True,
            "calibration_method": cal_report["selected_method"],
            "auroc": round(auc_m, 4),
            "brier_score": cal_m["brier_score"],
            "ici": cal_m["ici"],
            "oe_ratio": cal_m["oe_ratio"],
            "calibration_slope": cal_m["calibration_slope"],
            "monotonicity_passed": mono["passed"],
        }
        candidate_preds[name] = cal_p
        candidate_cal[name] = cal_report

    # Select best monotonic sklearn candidate by Brier score (tie-break AUROC)
    monotonic_cands = [n for n in sklearn_candidates if candidate_comparison[n]["monotonicity_passed"]]
    pool = monotonic_cands if monotonic_cands else list(sklearn_candidates)
    selected_name = min(
        pool,
        key=lambda n: (candidate_comparison[n]["brier_score"], -candidate_comparison[n]["auroc"]),
    )

    sel_probs = candidate_preds[selected_name]
    temporal_disc = compute_discrimination_metrics(
        y_eval, sel_probs, sample_weight=w_eval, n_bootstrap=n_bootstrap, seed=42
    )
    temporal_cal = compute_calibration_metrics(y_eval, sel_probs, sample_weight=w_eval)
    temporal_dca = compute_decision_curve(y_eval, sel_probs, sample_weight=w_eval)
    fairness = evaluate_disaggregated_fairness(df_ho_eval, y_eval, sel_probs, sample_weight=w_eval)
    h2h_prevent = (
        evaluate_head_to_head_vs_prevent(df_ho_eval, y_eval, sel_probs, sample_weight=w_eval)
        if tier == "tier2"
        else None
    )

    # Secondary 5-year (60m) temporal holdout & Non-Hispanic Asian survival evaluation (2011-2018)
    temporal_pipe = _build_candidate_pipeline(selected_name, tier)
    temporal_pipe.fit(df_tr_fit[feat_cols], y_fit, classifier__sample_weight=w_fit)
    df_11_18 = df.loc[df["cycle_id"].isin(SURVIVAL_MODERN_CYCLES)].reset_index(drop=True)
    p_11_18 = apply_calibrator(
        temporal_pipe.predict_proba(df_11_18[feat_cols])[:, 1], candidate_cal[selected_name]["params"]
    )
    c_index_11_18 = compute_survival_c_index(df_11_18["followup_months"], df_11_18["event_code"], p_11_18)
    asian_mask = df_11_18["race_ethnicity"] == "non_hispanic_asian"
    df_asian = df_11_18.loc[asian_mask]
    p_asian = p_11_18[asian_mask.to_numpy()]
    asian_eval = {
        "n_rows": int(len(df_asian)),
        "fatal_cvd_events": int((df_asian["event_code"] == 1).sum()),
        "survival_c_index": compute_survival_c_index(
            df_asian["followup_months"], df_asian["event_code"], p_asian
        ),
        "note": "Non-Hispanic Asian subgroup from NHANES 2011-2018 (RIDRETH3 == 6); short follow-up limits 10-yr calibration power.",
    }

    df_5y = df.loc[df["cycle_id"].isin(HOLDOUT_5YR_CYCLES)].reset_index(drop=True)
    y_5y, w_5y, m_5y = compute_ipcw_10yr_targets(
        df_5y["followup_months"], df_5y["event_code"], horizon_months=60.0
    )
    df_5y_eval = df_5y.loc[m_5y].reset_index(drop=True)
    p_5y_eval = apply_calibrator(
        temporal_pipe.predict_proba(df_5y_eval[feat_cols])[:, 1], candidate_cal[selected_name]["params"]
    )
    c_index_5y = (
        round(float(roc_auc_score(y_5y[m_5y], p_5y_eval, sample_weight=w_5y[m_5y])), 4)
        if len(np.unique(y_5y[m_5y])) == 2
        else None
    )

    # Full-cohort survival C-index on post-training temporal window (2007-2018)
    df_07_18 = df.loc[~df["cycle_id"].isin(TRAIN_TEMPORAL_CYCLES)].reset_index(drop=True)
    p_07_18 = apply_calibrator(
        temporal_pipe.predict_proba(df_07_18[feat_cols])[:, 1], candidate_cal[selected_name]["params"]
    )
    c_index_07_18 = compute_survival_c_index(df_07_18["followup_months"], df_07_18["event_code"], p_07_18)

    # 2. Final production fit on complete 10-yr uncensored 1999-2008 subcohort (N ~ 15,583)
    df_final = df.loc[df["cycle_id"].isin(FINAL_TRAIN_CYCLES)].reset_index(drop=True)
    y_fin_all, w_fin_all, m_fin = compute_ipcw_10yr_targets(
        df_final["followup_months"], df_final["event_code"], horizon_months=120.0
    )
    df_fin_fit = df_final.loc[m_fin].reset_index(drop=True)
    y_fin = y_fin_all[m_fin]
    w_fin = w_fin_all[m_fin]

    final_cal_report = _oof_calibrate_pipeline(df_fin_fit, y_fin, w_fin, model_name=selected_name, tier=tier)
    final_pipe = _build_candidate_pipeline(selected_name, tier)
    final_pipe.fit(df_fin_fit[feat_cols], y_fin, classifier__sample_weight=w_fin)

    final_mono = verify_clinical_monotonicity(
        lambda x: apply_calibrator(final_pipe.predict_proba(x[feat_cols])[:, 1], final_cal_report["params"]),
        tier=tier,
    )
    model_path = artifacts_dir / f"{tier}_fatal_cvd.skops"
    save_skops_model(final_pipe, model_path)

    return {
        "tier": tier,
        "feature_columns": feat_cols,
        "selected_model": selected_name,
        "artifact_path": str(model_path),
        "artifact_sha256": file_sha256(model_path),
        "artifact_size_bytes": model_path.stat().st_size,
        "final_train_n": int(len(df_fin_fit)),
        "final_train_events_10yr": int(y_fin.sum()),
        "calibration_params": final_cal_report["params"],
        "calibration_oof_comparison": final_cal_report["comparison"],
        "candidate_comparison_temporal_2007_2010": candidate_comparison,
        "temporal_holdout_2007_2010": {
            "discrimination": temporal_disc,
            "calibration": temporal_cal,
            "decision_curve": temporal_dca,
            "brier_baseline_null": round(float(brier_score_loss(y_eval, np.full_like(y_eval, np.average(y_eval, weights=w_eval), dtype=float), sample_weight=w_eval)), 6),
        },
        "temporal_2011_2014_5yr_auroc": c_index_5y,
        "survival_c_index_2007_2018": c_index_07_18,
        "survival_c_index_2011_2018": c_index_11_18,
        "nh_asian_2011_2018_evaluation": asian_eval,
        "head_to_head_vs_prevent": h2h_prevent,
        "fairness_disaggregated": fairness,
        "monotonicity_audit": final_mono,
    }


def run_training(
    data_path: Path,
    artifacts_dir: Path,
    n_bootstrap: int = 1000,
    mlflow_tracking_uri: str | None = None,
) -> dict[str, Any]:
    """Train Tier 1 & Tier 2 Fatal CVD models, track in MLflow, and save model_card.json."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(data_path)
    data_sha = file_sha256(data_path)

    uri = mlflow_tracking_uri or f"sqlite:///{Path('mlruns.db').resolve()}"
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment("cdss_v2_fatal_cvd")

    tier_reports: dict[str, Any] = {}
    with mlflow.start_run(run_name=f"train_v2_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}"):
        mlflow.log_params(
            {
                "data_path": str(data_path),
                "data_sha256": data_sha[:16],
                "n_rows_total": len(df),
                "temporal_train": "1999-2006",
                "temporal_holdout": "2007-2010",
                "final_train": "1999-2008",
            }
        )
        for tier in ("tier1", "tier2"):
            rep = _train_and_evaluate_tier(df, tier=tier, artifacts_dir=artifacts_dir, n_bootstrap=n_bootstrap)
            tier_reports[tier] = rep
            ho = rep["temporal_holdout_2007_2010"]
            mlflow.log_metrics(
                {
                    f"{tier}_auroc_2007_2010": ho["discrimination"]["auroc"] or 0.0,
                    f"{tier}_auprc_2007_2010": ho["discrimination"]["auprc"] or 0.0,
                    f"{tier}_brier_2007_2010": ho["calibration"]["brier_score"],
                    f"{tier}_ici_2007_2010": ho["calibration"]["ici"],
                    f"{tier}_oe_2007_2010": ho["calibration"]["oe_ratio"] or 0.0,
                    f"{tier}_slope_2007_2010": ho["calibration"]["calibration_slope"] or 0.0,
                    f"{tier}_c_index_2007_2018": rep["survival_c_index_2007_2018"] or 0.0,
                }
            )

    model_card = {
        "schema_version": "2.0",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "outcome_type": "10y_fatal_cvd_mortality",
        "outcome_label": "10-Year Fatal CVD Mortality Risk (NHANES + NCHS 2019 LMF — NOT Total CVD)",
        "dataset_path": str(data_path),
        "dataset_sha256": data_sha,
        "dataset_n_rows": int(len(df)),
        "training_cohorts": {
            "temporal_cv_train": list(TRAIN_TEMPORAL_CYCLES),
            "temporal_10yr_holdout": list(HOLDOUT_10YR_CYCLES),
            "final_production_fit": list(FINAL_TRAIN_CYCLES),
        },
        "package_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "skops": skops.__version__,
            "lifelines": lifelines.__version__,
        },
        "tiers": tier_reports,
        "disclosures": [
            "Model predicts 10-Year FATAL CVD mortality only (heart disease 001 + stroke 005); non-fatal MI/stroke are unobserved.",
            "75.3% of NHANES deaths are non-CVD competing causes; IPCW + competing-risk coding (event_code=3 -> y=0) prevents naive survival inflation.",
            "Derived on US population (1999-2008); domain shift to Indonesia requires pairing with ESC SCORE2 Asia-Pacific Very High-Risk & WHO 2019 SEA.",
        ],
    }

    card_path = artifacts_dir / "model_card.json"
    card_path.write_text(json.dumps(model_card, indent=2) + "\n", encoding="utf-8")
    return model_card


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate CDSS v2.0 Fatal CVD ML models.")
    parser.add_argument("--data-path", default="data/processed/nhanes_cleanpp_1999_2018.parquet")
    parser.add_argument("--artifacts-dir", default="artifacts")
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    args = parser.parse_args()

    card = run_training(
        data_path=Path(args.data_path),
        artifacts_dir=Path(args.artifacts_dir),
        n_bootstrap=args.n_bootstrap,
    )
    summary = {
        tier: {
            "selected_model": rep["selected_model"],
            "artifact_kb": round(rep["artifact_size_bytes"] / 1024, 1),
            "auroc": rep["temporal_holdout_2007_2010"]["discrimination"]["auroc"],
            "auprc": rep["temporal_holdout_2007_2010"]["discrimination"]["auprc"],
            "oe_ratio": rep["temporal_holdout_2007_2010"]["calibration"]["oe_ratio"],
            "slope": rep["temporal_holdout_2007_2010"]["calibration"]["calibration_slope"],
            "brier": rep["temporal_holdout_2007_2010"]["calibration"]["brier_score"],
            "ici": rep["temporal_holdout_2007_2010"]["calibration"]["ici"],
            "mono_passed": rep["monotonicity_audit"]["passed"],
            "c_index_07_18": rep["survival_c_index_2007_2018"],
        }
        for tier, rep in card["tiers"].items()
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
