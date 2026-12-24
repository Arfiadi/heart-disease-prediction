"""Unified CDSS v2.0 business-logic orchestrator shared by FastAPI and Streamlit."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from src.baselines import run_baseline_suite, simulate_modifiable_interventions
from src.core import (
    AcuteSymptomFlags,
    AssessmentResult,
    BaselineRiskEstimate,
    EligibilityContext,
    MLFatalRiskEstimate,
    RiskTier,
    Tier1PatientInput,
    Tier2PatientInput,
    check_ood_envelope,
    classify_clinical_risk_tier,
    evaluate_eligibility_and_safety,
)
from src.models.calibration import apply_calibrator, load_skops_model
from src.rag import GuidelineHybridRetriever
from src.services.audit_logger import AuditLogger
from src.services.llm_advisor import generate_clinical_advisory


@dataclass
class CDSSRuntimeResources:
    """Cached runtime artifacts shared across assessments."""

    model_card: dict[str, Any]
    dataset_card: dict[str, Any]
    tier_models: dict[str, Any]
    retriever: GuidelineHybridRetriever


@lru_cache(maxsize=1)
def get_runtime_resources(
    artifacts_dir: str = "artifacts",
    processed_dir: str = "data/processed",
    guidelines_path: str = "data/guidelines/cardiovascular_guidelines_v2.json",
) -> CDSSRuntimeResources:
    """Load and cache skops models, cards, and hybrid RAG retriever."""
    art = Path(artifacts_dir)
    proc = Path(processed_dir)
    mc_path = art / "model_card.json"
    dc_path = proc / "dataset_card.json"
    model_card = json.loads(mc_path.read_text(encoding="utf-8")) if mc_path.exists() else {}
    dataset_card = json.loads(dc_path.read_text(encoding="utf-8")) if dc_path.exists() else {}

    tier_models: dict[str, Any] = {}
    for tier in ("tier1", "tier2"):
        mp = art / f"{tier}_fatal_cvd.skops"
        if mp.exists():
            tier_models[tier] = load_skops_model(mp)

    retriever = GuidelineHybridRetriever(corpus_path=guidelines_path)
    return CDSSRuntimeResources(
        model_card=model_card,
        dataset_card=dataset_card,
        tier_models=tier_models,
        retriever=retriever,
    )


def _patient_to_ml_dataframe(patient: Tier1PatientInput | Tier2PatientInput, feature_cols: list[str]) -> pd.DataFrame:
    row: dict[str, Any] = {
        "age_years": float(patient.age_years),
        "sex": patient.sex,
        "sbp_mmhg": float(patient.sbp_mmhg),
        "dbp_mmhg": float(patient.dbp_mmhg),
        "bmi_kg_m2": float(patient.bmi_kg_m2),
        "waist_cm": float(patient.waist_cm) if patient.waist_cm is not None else np.nan,
        "smoking_status": patient.smoking_status,
        "diabetes_hx": 1.0 if patient.diabetes_hx else 0.0,
        "bp_meds": 1.0 if patient.bp_meds else 0.0,
        "physical_activity": patient.physical_activity,
        "family_hx_early_cvd": 1.0 if patient.family_hx_early_cvd else 0.0,
    }
    if isinstance(patient, Tier2PatientInput):
        row.update(
            {
                "total_chol_mg_dl": float(patient.total_chol_mg_dl),
                "hdl_chol_mg_dl": float(patient.hdl_chol_mg_dl),
                "hba1c_pct": float(patient.hba1c_pct) if patient.hba1c_pct is not None else np.nan,
                "egfr_ckdepi2021": float(patient.egfr_ckdepi2021) if patient.egfr_ckdepi2021 is not None else np.nan,
                "statin_use": 1.0 if patient.statin_use else 0.0,
                "uacr_mg_g": float(patient.uacr_mg_g) if patient.uacr_mg_g is not None else np.nan,
            }
        )
    return pd.DataFrame([{col: row.get(col, np.nan) for col in feature_cols}])


def _fatal_risk_band(risk_pct: float) -> str:
    if risk_pct < 2.0:
        return "low"
    if risk_pct < 5.0:
        return "moderate"
    if risk_pct < 10.0:
        return "high"
    return "very_high"


def predict_ml_fatal_cvd(
    patient: Tier1PatientInput | Tier2PatientInput,
    resources: CDSSRuntimeResources,
) -> MLFatalRiskEstimate | None:
    """Predict calibrated 10-Year Fatal CVD Mortality Risk from Layer 1B skops model."""
    tier: Literal["tier1", "tier2"] = "tier2" if isinstance(patient, Tier2PatientInput) else "tier1"
    model = resources.tier_models.get(tier)
    tier_meta = resources.model_card.get("tiers", {}).get(tier)
    if model is None or not tier_meta:
        return None

    feat_cols = list(tier_meta["feature_columns"])
    x_df = _patient_to_ml_dataframe(patient, feat_cols)
    raw_prob = model.predict_proba(x_df)[:, 1]
    cal_prob = float(apply_calibrator(raw_prob, tier_meta["calibration_params"])[0])
    risk_pct = round(cal_prob * 100.0, 2)

    return MLFatalRiskEstimate(
        model_name=tier_meta["selected_model"],
        model_version=str(resources.model_card.get("schema_version", "2.0")),
        tier=tier,
        outcome_label="10-Year Fatal CVD Mortality Risk",
        horizon_years=10,
        risk_pct=risk_pct,
        risk_band=_fatal_risk_band(risk_pct),
        calibration_note=(
            "Fatal CVD mortality ONLY (NHANES 1999–2008 + NCHS 2019 LMF; NOT Total CVD). "
            f"OOF {tier_meta['calibration_params'].get('method', 'uncalibrated')}; "
            "US-derived model — pair with ESC SCORE2-AP Very High-Risk / WHO 2019 SEA for Indonesia."
        ),
    )


def _derive_risk_tier(
    patient: Tier1PatientInput | Tier2PatientInput,
    baselines: list[BaselineRiskEstimate],
) -> RiskTier:
    # Prefer AHA PREVENT 10-yr total_cvd (Tier 2), else WHO 2019 SEA, else JAKVAS category
    prevent_10 = next(
        (
            e
            for e in baselines
            if e.engine == "AHA-PREVENT"
            and e.horizon_years == 10
            and e.outcome == "total_cvd"
            and e.applicable
            and e.risk_pct is not None
        ),
        None,
    )
    if prevent_10 is not None and prevent_10.risk_pct is not None:
        return classify_clinical_risk_tier(prevent_10.risk_pct)  # type: ignore[return-value]

    who_10 = next(
        (e for e in baselines if e.engine == "WHO-2019-SEA" and e.applicable and e.risk_pct is not None),
        None,
    )
    if who_10 is not None and who_10.risk_pct is not None:
        return classify_clinical_risk_tier(who_10.risk_pct)  # type: ignore[return-value]

    jakvas = next((e for e in baselines if e.engine == "JAKVAS" and e.applicable), None)
    if jakvas is not None and jakvas.risk_category:
        return {"low": "low", "moderate": "intermediate", "high": "high"}.get(
            jakvas.risk_category, "intermediate"
        )  # type: ignore[return-value]

    return "intermediate" if patient.diabetes_hx else "low"


def _build_clinical_tags(
    patient: Tier1PatientInput | Tier2PatientInput,
    gate_warning_codes: set[str],
) -> list[str]:
    tags: list[str] = ["lifestyle", "followup"]
    if "SEVERE_HTN_ALERT" in gate_warning_codes:
        tags.append("severe_htn")
    if patient.sbp_mmhg >= 130.0 or patient.bp_meds:
        tags.append("hypertension")
    if patient.smoking_status == "current":
        tags.append("smoking")
    if patient.diabetes_hx:
        tags.append("diabetes")
    if isinstance(patient, Tier2PatientInput):
        tags.append("lipids")
        if (patient.egfr_ckdepi2021 is not None and patient.egfr_ckdepi2021 < 60.0) or (
            patient.uacr_mg_g is not None and patient.uacr_mg_g >= 30.0
        ):
            tags.append("ckd")
    else:
        tags.append("tier1")
    return tags


def assess_patient(
    acute_flags: AcuteSymptomFlags,
    eligibility: EligibilityContext,
    patient: Tier1PatientInput | Tier2PatientInput,
    *,
    allow_live_llm: bool | None = None,
    log_audit: bool = True,
    audit_logger: AuditLogger | None = None,
    subject_id: str | None = None,
    resources: CDSSRuntimeResources | None = None,
) -> AssessmentResult:
    """Run full Layer 0–4 CDSS v2.0 assessment pipeline."""
    assessment_id = str(uuid.uuid4())
    tier: Literal["tier1", "tier2"] = "tier2" if isinstance(patient, Tier2PatientInput) else "tier1"
    logger_inst = audit_logger or AuditLogger()

    # Layer 0: Eligibility, Acute SKA Bypass & Severe HTN Gate
    gate = evaluate_eligibility_and_safety(acute_flags, eligibility, patient)
    if not gate.eligible:
        result = AssessmentResult(
            assessment_id=assessment_id,
            tier=tier,
            gate_decision=gate,
        )
        if log_audit:
            logger_inst.log_assessment(result, subject_id=subject_id)
        return result

    res = resources or get_runtime_resources()

    # Layer 0: OOD Envelope Check (no silent clipping)
    ood_warnings = check_ood_envelope(patient)

    # Layer 1A: Deterministic Clinical Baselines & Layer 2: Exact What-If Simulator
    baselines = run_baseline_suite(patient)
    what_ifs = simulate_modifiable_interventions(patient)

    # Layer 1B: Calibrated Competing-Risk ML (10-Yr Fatal CVD Mortality ONLY)
    ml_fatal = predict_ml_fatal_cvd(patient, res)

    # Layer 3: Hybrid RAG + Gemini 3.8 Flash / Deterministic Fallback
    risk_tier = _derive_risk_tier(patient, baselines)
    gate_codes = {w.code for w in gate.warnings}
    tags = _build_clinical_tags(patient, gate_codes)
    query = (
        f"pencegahan primer kardiovaskular {tier} risiko {risk_tier} "
        f"{' '.join(tags)}"
    )
    chunks = res.retriever.retrieve(
        query=query,
        risk_tier=risk_tier,
        mode=tier,
        clinical_tags=tags,
        top_k=5,
    )
    advisory = generate_clinical_advisory(
        patient=patient,
        risk_tier=risk_tier,
        baseline_estimates=baselines,
        ml_fatal_risk=ml_fatal,
        what_if_scenarios=what_ifs,
        retrieved_chunks=chunks,
        allow_live_llm=allow_live_llm,
    )

    result = AssessmentResult(
        assessment_id=assessment_id,
        tier=tier,
        gate_decision=gate,
        ood_warnings=ood_warnings,
        baseline_estimates=baselines,
        ml_fatal_risk=ml_fatal,
        what_if_scenarios=what_ifs,
        advisory=advisory.model_dump(),
    )

    # Layer 4: Zero-PII AuditEvent Logging
    if log_audit:
        logger_inst.log_assessment(result, subject_id=subject_id)
    return result
