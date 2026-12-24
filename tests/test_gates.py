"""Unit tests for Layer 0 eligibility, acute SKA bypass, banned features, and OOD checks."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.core import (
    BANNED_DOWNSTREAM_FEATURES,
    AcuteSymptomFlags,
    EligibilityContext,
    Tier1PatientInput,
    Tier2PatientInput,
    check_ood_envelope,
    evaluate_eligibility_and_safety,
)


def _base_tier1(**overrides) -> Tier1PatientInput:
    payload = {
        "age_years": 50,
        "sex": "male",
        "sbp_mmhg": 130.0,
        "dbp_mmhg": 82.0,
        "bmi_kg_m2": 25.0,
        "smoking_status": "never",
        "diabetes_hx": False,
        "bp_meds": False,
        "physical_activity": "moderate",
    }
    payload.update(overrides)
    return Tier1PatientInput(**payload)


def _base_tier2(**overrides) -> Tier2PatientInput:
    payload = {
        "age_years": 50,
        "sex": "female",
        "sbp_mmhg": 135.0,
        "dbp_mmhg": 85.0,
        "bmi_kg_m2": 27.0,
        "smoking_status": "never",
        "diabetes_hx": False,
        "bp_meds": False,
        "physical_activity": "moderate",
        "total_chol_mg_dl": 200.0,
        "hdl_chol_mg_dl": 50.0,
        "statin_use": False,
        "egfr_ckdepi2021": 90.0,
    }
    payload.update(overrides)
    return Tier2PatientInput(**payload)


@pytest.mark.parametrize(
    "flag_name",
    [
        "acute_chest_pain_gt_15m",
        "dyspnea_at_rest",
        "diaphoresis",
        "syncope",
        "hemodynamic_instability",
    ],
)
def test_acute_ska_red_flag_bypass(flag_name: str) -> None:
    patient = _base_tier2()
    flags = AcuteSymptomFlags(**{flag_name: True})
    decision = evaluate_eligibility_and_safety(flags, EligibilityContext(), patient)

    assert decision.status == "bypass_acute_ska"
    assert decision.eligible is False
    assert decision.escalation_action is not None
    assert "HK.01.07/MENKES/876/2026" in decision.escalation_action
    assert any(w.code == "ACUTE_SKA_BYPASS" and w.severity == "critical" for w in decision.warnings)


@pytest.mark.parametrize(
    "code",
    [
        "I20", "I20.0", "I21", "I21.9", "I22.1", "I23.0", "I24.9", "I25.1",
        "I50", "I50.0",
        "I60", "I61.9", "I63.9", "I64", "I65.2", "I66.0", "I67.9", "I68.0", "I69.3",
        "I70.2", "I71.4", "I72.0", "I73.9",
        "Z95.1", "Z95.5", "i21.0", " z95.5 ",
    ],
)
def test_secondary_prevention_icd10_exclusions(code: str) -> None:
    decision = evaluate_eligibility_and_safety(
        AcuteSymptomFlags(),
        EligibilityContext(icd10_codes=[code]),
        _base_tier1(),
    )
    assert decision.status == "oos_secondary_prevention"
    assert decision.eligible is False


@pytest.mark.parametrize("code", ["I10", "E11", "E11.9", "Z82.4", "Z95.0", "J06.9"])
def test_non_exclusion_icd10_codes_remain_eligible(code: str) -> None:
    decision = evaluate_eligibility_and_safety(
        AcuteSymptomFlags(),
        EligibilityContext(icd10_codes=[code]),
        _base_tier1(),
    )
    assert decision.status == "eligible_tier1"
    assert decision.eligible is True


def test_chronic_stable_chest_pain_routes_to_rf_cl() -> None:
    decision = evaluate_eligibility_and_safety(
        AcuteSymptomFlags(),
        EligibilityContext(chronic_stable_chest_pain=True),
        _base_tier2(),
    )
    assert decision.status == "oos_chronic_chest_pain"
    assert decision.eligible is False
    assert decision.routing_note is not None
    assert "RF-CL" in decision.routing_note


@pytest.mark.parametrize(
    "patient_overrides,ctx_overrides",
    [
        ({"age_years": 29}, {}),
        ({"age_years": 80}, {}),
        ({}, {"is_pregnant": True}),
        ({}, {"congenital_or_severe_valvular_hd": True}),
    ],
)
def test_oos_population_gates(patient_overrides: dict, ctx_overrides: dict) -> None:
    decision = evaluate_eligibility_and_safety(
        AcuteSymptomFlags(),
        EligibilityContext(**ctx_overrides),
        _base_tier1(**patient_overrides),
    )
    assert decision.status == "oos_population"
    assert decision.eligible is False


def test_severe_hypertension_alert_without_silent_clipping() -> None:
    patient_sbp = _base_tier2(sbp_mmhg=190.0, dbp_mmhg=100.0)
    dec_sbp = evaluate_eligibility_and_safety(AcuteSymptomFlags(), EligibilityContext(), patient_sbp)
    assert dec_sbp.status == "eligible_tier2"
    assert dec_sbp.eligible is True
    assert patient_sbp.sbp_mmhg == 190.0
    assert any(w.code == "SEVERE_HTN_ALERT" and w.severity == "critical" for w in dec_sbp.warnings)

    patient_dbp = _base_tier1(sbp_mmhg=175.0, dbp_mmhg=125.0)
    dec_dbp = evaluate_eligibility_and_safety(AcuteSymptomFlags(), EligibilityContext(), patient_dbp)
    assert dec_dbp.eligible is True
    assert patient_dbp.dbp_mmhg == 125.0
    assert any(w.code == "SEVERE_HTN_ALERT" for w in dec_dbp.warnings)


@pytest.mark.parametrize("bad_field", sorted(BANNED_DOWNSTREAM_FEATURES))
def test_schema_forbids_banned_downstream_features(bad_field: str) -> None:
    with pytest.raises(ValidationError):
        _base_tier2(**{bad_field: 1})


@pytest.mark.parametrize("pii_field", ["patient_name", "nik", "medical_record_number", "dob"])
def test_schema_forbids_arbitrary_pii_fields(pii_field: str) -> None:
    with pytest.raises(ValidationError):
        _base_tier1(**{pii_field: "REDACTED"})


def test_tier2_auto_computes_egfr_from_creatinine() -> None:
    patient = _base_tier2(egfr_ckdepi2021=None, creatinine_mg_dl=0.9, age_years=55, sex="female")
    assert patient.egfr_ckdepi2021 is not None
    assert 70.0 < patient.egfr_ckdepi2021 < 80.0


def test_ood_envelope_warns_without_mutating_inputs() -> None:
    patient = _base_tier2(
        sbp_mmhg=192.0,
        bmi_kg_m2=42.5,
        total_chol_mg_dl=350.0,
        hdl_chol_mg_dl=18.0,
        egfr_ckdepi2021=12.0,
        hba1c_pct=16.0,
        uacr_mg_g=26000.0,
    )
    warnings = check_ood_envelope(patient)
    codes = {w.code for w in warnings}
    assert {
        "OOD_SBP_ABOVE_180",
        "OOD_BMI_PREVENT_RANGE",
        "OOD_TC_PREVENT_RANGE",
        "OOD_HDL_PREVENT_RANGE",
        "OOD_EGFR_PREVENT_RANGE",
        "OOD_HBA1C_PREVENT_RANGE",
        "OOD_UACR_PREVENT_RANGE",
    }.issubset(codes)
    # Confirm values were never silently clipped
    assert patient.sbp_mmhg == 192.0
    assert patient.bmi_kg_m2 == 42.5
    assert patient.total_chol_mg_dl == 350.0
    assert patient.hdl_chol_mg_dl == 18.0
    assert patient.egfr_ckdepi2021 == 12.0
