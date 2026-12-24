"""FastAPI microservice exposing CDSS v2.0 primary prevention endpoints and SATUSEHAT FHIR R4."""

from __future__ import annotations

import os
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from src.baselines.prevent_coeffs import PREVENT_COEFFS
from src.core.schemas import (
    AcuteSymptomFlags,
    AssessmentResult,
    EligibilityContext,
    Tier1PatientInput,
    Tier2PatientInput,
)
from src.services.audit_logger import AuditLogger
from src.services.fhir_mapper import from_fhir_bundle, to_fhir_risk_assessment
from src.services.orchestrator import assess_patient, get_runtime_resources

DEFAULT_CORS = ["http://localhost:8501", "http://127.0.0.1:8501"]
cors_origins = [
    o.strip()
    for o in os.getenv("CDSS_CORS_ORIGINS", ",".join(DEFAULT_CORS)).split(",")
    if o.strip()
]

app = FastAPI(
    title="Heart Disease Primary Prevention CDSS v2.0 API",
    version="2.0.0",
    description=(
        "HCP-facing Primary Care Cardiovascular Risk Stratification & Preventive Follow-Up CDSS. "
        "Separates deterministic Total CVD baselines from NHANES 10-Year Fatal CVD Mortality ML."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class AssessRequest(BaseModel):
    """Structured primary-prevention screening request (Tier 2 listed first for clean union binding)."""

    acute_flags: AcuteSymptomFlags = Field(default_factory=AcuteSymptomFlags)
    eligibility: EligibilityContext = Field(default_factory=EligibilityContext)
    patient: Tier2PatientInput | Tier1PatientInput
    allow_live_llm: bool | None = None
    subject_id: str | None = None


class FhirRiskAssessmentRequest(BaseModel):
    """SATUSEHAT-aligned FHIR R4 Bundle assessment request."""

    bundle: dict[str, Any]
    patient_ihs: str
    encounter_id: str
    practitioner_ihs: str
    basis_references: list[str] | None = None
    allow_live_llm: bool | None = None


class ClinicianDecisionRequest(BaseModel):
    """HITL clinician confirmation or override logging request."""

    assessment_id: str
    clinician_id: str
    decision: Literal["confirmed", "overridden"]
    override_reason: str | None = None
    notes: str | None = None


@app.get("/health/ready")
def health_ready() -> JSONResponse:
    """Verify readiness of PREVENT coefficients, RAG corpus, skops models, and model card."""
    try:
        resources = get_runtime_resources()
        checks = {
            "prevent_coeffs_count": len(PREVENT_COEFFS),
            "prevent_ok": len(PREVENT_COEFFS) == 60,
            "rag_chunks_count": len(resources.retriever.chunks),
            "rag_ok": len(resources.retriever.chunks) > 0,
            "tier1_skops_ok": "tier1" in resources.tier_models,
            "tier2_skops_ok": "tier2" in resources.tier_models,
            "model_card_ok": bool(resources.model_card),
        }
        all_ok = all(
            (
                checks["prevent_ok"],
                checks["rag_ok"],
                checks["tier1_skops_ok"],
                checks["tier2_skops_ok"],
                checks["model_card_ok"],
            )
        )
        return JSONResponse(
            status_code=200 if all_ok else 503,
            content={"status": "ready" if all_ok else "degraded", "checks": checks},
        )
    except Exception as exc:
        return JSONResponse(
            status_code=503,
            content={"status": "degraded", "error": type(exc).__name__},
        )


@app.get("/api/v1/model-card")
def get_model_card() -> dict[str, Any]:
    """Serve TRIPOD+AI model card and NHANES dataset card metadata."""
    resources = get_runtime_resources()
    return {
        "model_card": resources.model_card,
        "dataset_card": resources.dataset_card,
    }


@app.post("/api/v1/assess", response_model=AssessmentResult)
def assess(req: AssessRequest) -> AssessmentResult:
    """Run full Layer 0–4 CDSS v2.0 assessment."""
    return assess_patient(
        acute_flags=req.acute_flags,
        eligibility=req.eligibility,
        patient=req.patient,
        allow_live_llm=req.allow_live_llm,
        subject_id=req.subject_id,
    )


@app.post("/api/v1/fhir/risk-assessment")
def fhir_risk_assessment(req: FhirRiskAssessmentRequest) -> dict[str, Any]:
    """Parse a SATUSEHAT FHIR R4 Bundle, assess risk, and return a FHIR RiskAssessment."""
    try:
        acute_flags, eligibility, patient = from_fhir_bundle(req.bundle)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    result = assess_patient(
        acute_flags=acute_flags,
        eligibility=eligibility,
        patient=patient,
        allow_live_llm=req.allow_live_llm,
        subject_id=req.patient_ihs,
    )
    return to_fhir_risk_assessment(
        result=result,
        patient_ihs=req.patient_ihs,
        encounter_id=req.encounter_id,
        practitioner_ihs=req.practitioner_ihs,
        basis_references=req.basis_references,
    )


@app.post("/api/v1/audit/decision")
def record_clinician_decision(req: ClinicianDecisionRequest) -> dict[str, Any]:
    """Record a pseudonymized HITL clinician confirmation or override event."""
    logger = AuditLogger()
    record = logger.log_clinician_decision(
        assessment_id=req.assessment_id,
        clinician_id=req.clinician_id,
        decision=req.decision,
        override_reason=req.override_reason,
        notes=req.notes,
    )
    return {"status": "recorded", "audit_event": record}
