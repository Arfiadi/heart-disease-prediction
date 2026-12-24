"""Pydantic v2 domain contracts for CDSS v2.0 primary prevention workflow."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

RiskTier = Literal["low", "borderline", "intermediate", "high"]
GateStatus = Literal[
    "eligible_tier1",
    "eligible_tier2",
    "bypass_acute_ska",
    "oos_secondary_prevention",
    "oos_chronic_chest_pain",
    "oos_population",
]
WarningSeverity = Literal["info", "warning", "critical"]


class AcuteSymptomFlags(BaseModel):
    """Acute coronary syndrome red-flag symptoms checked at Step 0."""

    model_config = ConfigDict(extra="forbid")

    acute_chest_pain_gt_15m: bool = False
    dyspnea_at_rest: bool = False
    diaphoresis: bool = False
    syncope: bool = False
    hemodynamic_instability: bool = False

    @property
    def has_red_flag(self) -> bool:
        """Return True if any acute red-flag symptom requires immediate ED escalation."""
        return any(
            (
                self.acute_chest_pain_gt_15m,
                self.dyspnea_at_rest,
                self.diaphoresis,
                self.syncope,
                self.hemodynamic_instability,
            )
        )


class EligibilityContext(BaseModel):
    """Clinical eligibility context excluding secondary prevention and special populations."""

    model_config = ConfigDict(extra="forbid")

    prior_cvd_history: bool = False
    icd10_codes: list[str] = Field(default_factory=list)
    chronic_stable_chest_pain: bool = False
    is_pregnant: bool = False
    congenital_or_severe_valvular_hd: bool = False


class Tier1PatientInput(BaseModel):
    """Lab-free primary care T0 input contract (Tier 1: Puskesmas / CKG)."""

    model_config = ConfigDict(extra="forbid")

    # Wide physiological sanity bounds here so Layer 0 gates cleanly classify <30 / >79 as OOS.
    age_years: int = Field(..., gt=0, le=120)
    sex: Literal["female", "male"]
    sbp_mmhg: float = Field(..., ge=50.0, le=300.0)
    dbp_mmhg: float = Field(..., ge=30.0, le=200.0)
    bmi_kg_m2: float = Field(..., ge=10.0, le=80.0)
    smoking_status: Literal["never", "former", "current"]
    diabetes_hx: bool
    bp_meds: bool = False
    physical_activity: Literal["sedentary", "low", "moderate", "high"] = "moderate"
    waist_cm: float | None = Field(default=None, ge=40.0, le=220.0)
    family_hx_early_cvd: bool = False

    @model_validator(mode="after")
    def _validate_blood_pressure(self) -> Tier1PatientInput:
        if self.dbp_mmhg >= self.sbp_mmhg:
            raise ValueError("dbp_mmhg must be strictly lower than sbp_mmhg")
        return self


class Tier2PatientInput(Tier1PatientInput):
    """Lab-enhanced primary care T0 input contract (Tier 2: Klinik Pratama / MCU)."""

    total_chol_mg_dl: float = Field(..., ge=50.0, le=600.0)
    hdl_chol_mg_dl: float = Field(..., ge=10.0, le=200.0)
    statin_use: bool = False
    egfr_ckdepi2021: float | None = Field(default=None, ge=5.0, le=200.0)
    creatinine_mg_dl: float | None = Field(default=None, ge=0.2, le=20.0)
    hba1c_pct: float | None = Field(default=None, ge=3.0, le=20.0)
    uacr_mg_g: float | None = Field(default=None, ge=0.05, le=30000.0)
    ldl_chol_mg_dl: float | None = Field(default=None, ge=10.0, le=500.0)
    triglycerides_mg_dl: float | None = Field(default=None, ge=20.0, le=5000.0)
    fpg_mg_dl: float | None = Field(default=None, ge=30.0, le=800.0)

    @model_validator(mode="after")
    def _validate_lipids_and_egfr(self) -> Tier2PatientInput:
        if self.hdl_chol_mg_dl >= self.total_chol_mg_dl:
            raise ValueError("hdl_chol_mg_dl must be strictly lower than total_chol_mg_dl")
        if self.egfr_ckdepi2021 is None and self.creatinine_mg_dl is None:
            raise ValueError("Either egfr_ckdepi2021 or creatinine_mg_dl must be provided")
        if self.egfr_ckdepi2021 is None and self.creatinine_mg_dl is not None:
            from src.baselines.ckd_epi import compute_egfr_ckdepi_2021

            self.egfr_ckdepi2021 = compute_egfr_ckdepi_2021(
                creatinine_mg_dl=self.creatinine_mg_dl,
                age_years=self.age_years,
                sex=self.sex,
                round_int=False,
            )
        return self


class ClinicalWarning(BaseModel):
    """Structured non-silent warning emitted by safety gates, OOD checks, or baselines."""

    severity: WarningSeverity
    code: str
    message: str
    field: str | None = None


class GateDecision(BaseModel):
    """Layer 0 eligibility, safety bypass, and out-of-scope routing decision."""

    status: GateStatus
    eligible: bool
    reason: str
    escalation_action: str | None = None
    routing_note: str | None = None
    warnings: list[ClinicalWarning] = Field(default_factory=list)


class BaselineRiskEstimate(BaseModel):
    """Output of a deterministic clinical risk equation (Total CVD or score-based)."""

    engine: str
    variant: str
    region: str
    horizon_years: int
    outcome: str
    risk_pct: float | None = None
    risk_category: str | None = None
    score_raw: float | None = None
    applicable: bool = True
    in_calibration_range: bool = True
    citation: str
    notes: list[str] = Field(default_factory=list)
    warnings: list[ClinicalWarning] = Field(default_factory=list)


class MLFatalRiskEstimate(BaseModel):
    """Output of Layer 1B NHANES competing-risk ML model (Fatal CVD mortality only)."""

    model_name: str
    model_version: str
    tier: Literal["tier1", "tier2"]
    outcome_label: str = "10-Year Fatal CVD Mortality Risk"
    horizon_years: int = 10
    risk_pct: float
    risk_band: str
    calibration_note: str
    top_drivers: list[dict[str, Any]] = Field(default_factory=list)


class WhatIfScenario(BaseModel):
    """Exact counterfactual intervention simulation on deterministic clinical baselines."""

    scenario_id: str
    label: str
    intervention_description: str
    engine_used: str
    baseline_risk_pct: float
    projected_risk_pct: float
    abs_reduction_pct: float
    rel_reduction_pct: float
    notes: list[str] = Field(default_factory=list)


class AssessmentResult(BaseModel):
    """End-to-end CDSS v2.0 assessment payload shared by FastAPI and Streamlit."""

    assessment_id: str
    timestamp_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    tier: Literal["tier1", "tier2"]
    gate_decision: GateDecision
    ood_warnings: list[ClinicalWarning] = Field(default_factory=list)
    baseline_estimates: list[BaselineRiskEstimate] = Field(default_factory=list)
    ml_fatal_risk: MLFatalRiskEstimate | None = None
    what_if_scenarios: list[WhatIfScenario] = Field(default_factory=list)
    advisory: dict[str, Any] | None = None
    disclaimer: str = (
        "Alat bantu keputusan klinis (CDSS) untuk tenaga kesehatan (HCP-facing) "
        "dan tujuan riset/edukasi. Bukan pengganti diagnosis maupun keputusan klinis dokter."
    )
