"""Integration tests for FastAPI CDSS v2.0 endpoints using TestClient (offline)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api.main import app


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[TestClient, Path]:
    audit_file = tmp_path / "audit_events.jsonl"
    monkeypatch.setenv("CDSS_AUDIT_LOG_PATH", str(audit_file))
    monkeypatch.setenv("CDSS_ALLOW_LIVE_LLM", "false")
    return TestClient(app), audit_file


def test_health_ready_and_model_card(client: tuple[TestClient, Path]) -> None:
    tc, _ = client
    res = tc.get("/health/ready")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ready"
    assert body["checks"]["prevent_coeffs_count"] == 60
    assert body["checks"]["tier1_skops_ok"] is True
    assert body["checks"]["tier2_skops_ok"] is True

    mc = tc.get("/api/v1/model-card")
    assert mc.status_code == 200
    assert mc.json()["model_card"]["outcome_type"] == "10y_fatal_cvd_mortality"


def test_assess_tier1_tier2_severe_htn_and_red_flag(client: tuple[TestClient, Path]) -> None:
    tc, audit_file = client

    # Tier 1
    r1 = tc.post(
        "/api/v1/assess",
        json={
            "patient": {
                "age_years": 48,
                "sex": "female",
                "sbp_mmhg": 122,
                "dbp_mmhg": 78,
                "bmi_kg_m2": 23.0,
                "smoking_status": "never",
                "diabetes_hx": False,
                "physical_activity": "moderate",
            },
            "subject_id": "RAW-PATIENT-001",
            "allow_live_llm": False,
        },
    )
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["tier"] == "tier1"
    assert d1["gate_decision"]["status"] == "eligible_tier1"
    assert d1["ml_fatal_risk"]["outcome_label"] == "10-Year Fatal CVD Mortality Risk"
    assert d1["advisory"]["source"] == "deterministic_fallback"

    # Tier 2 Severe HTN (SBP = 190)
    r2 = tc.post(
        "/api/v1/assess",
        json={
            "patient": {
                "age_years": 56,
                "sex": "male",
                "sbp_mmhg": 190,
                "dbp_mmhg": 102,
                "bmi_kg_m2": 29.0,
                "smoking_status": "current",
                "diabetes_hx": True,
                "total_chol_mg_dl": 240,
                "hdl_chol_mg_dl": 38,
                "egfr_ckdepi2021": 68,
                "hba1c_pct": 8.6,
            },
            "allow_live_llm": False,
        },
    )
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["tier"] == "tier2"
    assert any(w["code"] == "SEVERE_HTN_ALERT" for w in d2["gate_decision"]["warnings"])
    assert "SEVERE_HTN_EXERCISE_CONTRAINDICATION" in d2["advisory"]["contraindication_flags"]

    # Acute SKA Red-Flag Bypass
    r_ska = tc.post(
        "/api/v1/assess",
        json={
            "acute_flags": {"acute_chest_pain_gt_15m": True},
            "patient": {
                "age_years": 58,
                "sex": "male",
                "sbp_mmhg": 150,
                "dbp_mmhg": 92,
                "bmi_kg_m2": 27.0,
                "smoking_status": "current",
                "diabetes_hx": False,
            },
        },
    )
    assert r_ska.status_code == 200
    d_ska = r_ska.json()
    assert d_ska["gate_decision"]["status"] == "bypass_acute_ska"
    assert d_ska["baseline_estimates"] == []
    assert d_ska["ml_fatal_risk"] is None
    assert "HK.01.07/MENKES/876/2026" in d_ska["gate_decision"]["escalation_action"]

    # Confirm zero raw subject_id in audit log
    raw_log = audit_file.read_text(encoding="utf-8")
    assert "RAW-PATIENT-001" not in raw_log


def test_fhir_endpoint_and_hitl_decision(client: tuple[TestClient, Path]) -> None:
    tc, audit_file = client

    valid_bundle = {
        "resourceType": "Bundle",
        "entry": [
            {"resource": {"resourceType": "Patient", "gender": "female", "birthDate": "1976-04-01"}},
            {
                "resource": {
                    "resourceType": "Observation",
                    "effectiveDateTime": "2026-12-23T09:00:00+07:00",
                    "code": {"coding": [{"system": "http://loinc.org", "code": "85354-9"}]},
                    "component": [
                        {"code": {"coding": [{"system": "http://loinc.org", "code": "8480-6"}]}, "valueQuantity": {"value": 136}},
                        {"code": {"coding": [{"system": "http://loinc.org", "code": "8462-4"}]}, "valueQuantity": {"value": 84}},
                    ],
                }
            },
            {"resource": {"resourceType": "Observation", "code": {"coding": [{"system": "http://loinc.org", "code": "39156-5"}]}, "valueQuantity": {"value": 24.5}}},
            {"resource": {"resourceType": "Observation", "code": {"coding": [{"system": "http://loinc.org", "code": "2093-3"}]}, "valueQuantity": {"value": 205}}},
            {"resource": {"resourceType": "Observation", "code": {"coding": [{"system": "http://loinc.org", "code": "2085-9"}]}, "valueQuantity": {"value": 52}}},
            {"resource": {"resourceType": "Observation", "code": {"coding": [{"system": "http://loinc.org", "code": "98979-8"}]}, "valueQuantity": {"value": 92}}},
        ],
    }
    res = tc.post(
        "/api/v1/fhir/risk-assessment",
        json={
            "bundle": valid_bundle,
            "patient_ihs": "P20001",
            "encounter_id": "ENC-200",
            "practitioner_ihs": "N90001",
            "allow_live_llm": False,
        },
    )
    assert res.status_code == 200
    ra = res.json()
    assert ra["resourceType"] == "RiskAssessment"
    assert ra["occurrenceDateTime"].endswith("+00:00")

    # Invalid multi-ICD10 bundle must return 422
    bad_bundle = {
        "resourceType": "Bundle",
        "entry": [
            *valid_bundle["entry"],
            {
                "resource": {
                    "resourceType": "Condition",
                    "code": {
                        "coding": [
                            {"system": "http://hl7.org/fhir/sid/icd-10", "code": "I10"},
                            {"system": "http://hl7.org/fhir/sid/icd-10", "code": "E11"},
                        ]
                    },
                }
            },
        ],
    }
    res_bad = tc.post(
        "/api/v1/fhir/risk-assessment",
        json={
            "bundle": bad_bundle,
            "patient_ihs": "P20001",
            "encounter_id": "ENC-200",
            "practitioner_ihs": "N90001",
        },
    )
    assert res_bad.status_code == 422

    # HITL decision logging (pseudonymized clinician ID)
    dec = tc.post(
        "/api/v1/audit/decision",
        json={
            "assessment_id": ra["id"],
            "clinician_id": "DR-SECRET-NIK-12345",
            "decision": "overridden",
            "override_reason": "Riwayat keluarga kuat & CAC tinggi",
        },
    )
    assert dec.status_code == 200
    rec = dec.json()["audit_event"]
    assert rec["decision"] == "overridden"
    assert "DR-SECRET-NIK-12345" not in json.dumps(rec)
    assert "DR-SECRET-NIK-12345" not in audit_file.read_text(encoding="utf-8")
