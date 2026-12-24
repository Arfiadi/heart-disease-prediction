"""Unit tests for SATUSEHAT-aligned HL7 FHIR R4 Bundle parsing and RiskAssessment mapping."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from src.core import Tier2PatientInput
from src.services.fhir_mapper import (
    from_fhir_bundle,
    to_fhir_risk_assessment,
    to_satusehat_utc_datetime,
    validate_satusehat_condition,
    validate_satusehat_utc_string,
)
from src.services.orchestrator import assess_patient


def _build_tier2_bundle(
    *,
    extra_conditions: list[dict] | None = None,
    obs_date: str = "2026-12-23T14:30:00+07:00",
) -> dict:
    entries = [
        {
            "resource": {
                "resourceType": "Patient",
                "id": "P10000001",
                "gender": "male",
                "birthDate": "1972-05-10",
            }
        },
        {
            "resource": {
                "resourceType": "Observation",
                "effectiveDateTime": obs_date,
                "code": {"coding": [{"system": "http://loinc.org", "code": "85354-9"}]},
                "component": [
                    {
                        "code": {"coding": [{"system": "http://loinc.org", "code": "8480-6"}]},
                        "valueQuantity": {"value": 144, "code": "mm[Hg]"},
                    },
                    {
                        "code": {"coding": [{"system": "http://loinc.org", "code": "8462-4"}]},
                        "valueQuantity": {"value": 90, "code": "mm[Hg]"},
                    },
                ],
            }
        },
        {
            "resource": {
                "resourceType": "Observation",
                "effectiveDateTime": obs_date,
                "code": {"coding": [{"system": "http://loinc.org", "code": "39156-5"}]},
                "valueQuantity": {"value": 26.8, "code": "kg/m2"},
            }
        },
        {
            "resource": {
                "resourceType": "Observation",
                "effectiveDateTime": obs_date,
                "code": {"coding": [{"system": "http://loinc.org", "code": "72166-2"}]},
                "valueCodeableConcept": {
                    "coding": [{"system": "http://snomed.info/sct", "code": "449868002"}]
                },
            }
        },
        {
            "resource": {
                "resourceType": "Observation",
                "effectiveDateTime": obs_date,
                "code": {"coding": [{"system": "http://loinc.org", "code": "2093-3"}]},
                "valueQuantity": {"value": 225, "code": "mg/dL"},
            }
        },
        {
            "resource": {
                "resourceType": "Observation",
                "effectiveDateTime": obs_date,
                "code": {"coding": [{"system": "http://loinc.org", "code": "2085-9"}]},
                "valueQuantity": {"value": 44, "code": "mg/dL"},
            }
        },
        {
            "resource": {
                "resourceType": "Observation",
                "effectiveDateTime": obs_date,
                "code": {"coding": [{"system": "http://loinc.org", "code": "2160-0"}]},
                "valueQuantity": {"value": 88.4, "code": "umol/L"},
            }
        },
        {
            "resource": {
                "resourceType": "Observation",
                "effectiveDateTime": obs_date,
                "code": {"coding": [{"system": "http://loinc.org", "code": "98979-8"}]},
                "valueQuantity": {"value": 86, "code": "mL/min/{1.73_m2}"},
            }
        },
        {
            "resource": {
                "resourceType": "MedicationStatement",
                "status": "active",
                "medicationCodeableConcept": {"text": "Amlodipine"},
            }
        },
    ]
    if extra_conditions:
        for cond in extra_conditions:
            entries.append({"resource": cond})
    return {"resourceType": "Bundle", "type": "collection", "entry": entries}


def test_round_trip_bundle_to_risk_assessment() -> None:
    bundle = _build_tier2_bundle()
    flags, elig, patient = from_fhir_bundle(bundle, reference_date=datetime(2026, 12, 23, tzinfo=UTC))
    assert isinstance(patient, Tier2PatientInput)
    assert patient.age_years == 54
    assert patient.smoking_status == "current"
    assert patient.bp_meds is True
    assert abs((patient.creatinine_mg_dl or 0.0) - 1.0) < 1e-6
    assert patient.egfr_ckdepi2021 == 86.0

    result = assess_patient(flags, elig, patient, allow_live_llm=False, log_audit=False)
    ra = to_fhir_risk_assessment(
        result=result,
        patient_ihs="P10000001",
        encounter_id="ENC-001",
        practitioner_ihs="N10000002",
        basis_references=["Observation/bp-1"],
    )
    assert ra["resourceType"] == "RiskAssessment"
    assert ra["status"] == "final"
    assert ra["subject"]["reference"] == "Patient/P10000001"
    validate_satusehat_utc_string(ra["occurrenceDateTime"])

    outcome_codes = {
        p["outcome"]["coding"][0]["code"] for p in ra["prediction"]
    }
    assert {"49601007", "84114007", "230690007"}.issubset(outcome_codes)
    assert any(p["whenRange"]["high"]["code"] == "a" and p["whenRange"]["high"]["value"] == 10 for p in ra["prediction"])
    assert any("10-Year Fatal CVD Mortality Risk" in p["outcome"]["text"] for p in ra["prediction"])


def test_rejects_multi_icd10_per_condition() -> None:
    bad_cond = {
        "resourceType": "Condition",
        "code": {
            "coding": [
                {"system": "http://hl7.org/fhir/sid/icd-10", "code": "I10"},
                {"system": "http://hl7.org/fhir/sid/icd-10", "code": "E11"},
            ]
        },
    }
    with pytest.raises(ValueError, match="strictly 1 ICD-10"):
        validate_satusehat_condition(bad_cond)


def test_rejects_us_icd10_cm_system() -> None:
    bad_cond = {
        "resourceType": "Condition",
        "code": {
            "coding": [{"system": "http://hl7.org/fhir/sid/icd-10-cm", "code": "I21.9"}]
        },
    }
    with pytest.raises(ValueError, match="ICD-10-CM"):
        validate_satusehat_condition(bad_cond)


def test_wib_to_utc_and_min_date_enforcement() -> None:
    assert to_satusehat_utc_datetime("2026-12-23T14:30:00+07:00") == "2026-12-23T07:30:00+00:00"
    with pytest.raises(ValueError, match="2014-06-03"):
        to_satusehat_utc_datetime("2014-06-02T23:59:59+00:00")
    with pytest.raises(ValueError, match="naive"):
        to_satusehat_utc_datetime("2026-12-23T14:30:00")
    with pytest.raises(ValueError, match="UTC\\+00"):
        validate_satusehat_utc_string("2026-12-23T14:30:00+07:00")


@pytest.mark.parametrize("code", ["I21.9", "I64"])
def test_exclusion_icd10_in_bundle_triggers_secondary_prevention(code: str) -> None:
    cond = {
        "resourceType": "Condition",
        "code": {"coding": [{"system": "http://hl7.org/fhir/sid/icd-10", "code": code}]},
    }
    flags, elig, patient = from_fhir_bundle(_build_tier2_bundle(extra_conditions=[cond]))
    result = assess_patient(flags, elig, patient, allow_live_llm=False, log_audit=False)
    assert result.gate_decision.status == "oos_secondary_prevention"
    assert result.gate_decision.eligible is False
