"""SATUSEHAT-aligned HL7 FHIR R4 Bundle parser and RiskAssessment mapper.

Mandatory SATUSEHAT rules enforced:
- Uses WHO ICD-10 (2010 edition) system `http://hl7.org/fhir/sid/icd-10` (rejects US ICD-10-CM).
- Strictly 1 ICD-10 code per `Condition` resource.
- All `dateTime` values normalized to UTC+00 (`+00:00`) and >= `2014-06-03T00:00:00+00:00`.
- Uses race-free CKD-EPI 2021 eGFR LOINC `98979-8`.
"""

from __future__ import annotations

import re
from datetime import UTC, date, datetime
from typing import Any

from src.baselines.ckd_epi import umol_l_to_mg_dl
from src.core.constants import (
    CHOL_MG_TO_MMOL_SI,
    LOINC_CODES,
    SNOMED_OUTCOME_CODES,
    SNOMED_SMOKING_CODES,
)
from src.core.schemas import (
    AcuteSymptomFlags,
    AssessmentResult,
    EligibilityContext,
    Tier1PatientInput,
    Tier2PatientInput,
)

SATUSEHAT_MIN_DATETIME = datetime(2014, 6, 3, 0, 0, 0, tzinfo=UTC)
WHO_ICD10_SYSTEM = "http://hl7.org/fhir/sid/icd-10"
US_ICD10_CM_SYSTEM = "http://hl7.org/fhir/sid/icd-10-cm"
LOINC_SYSTEM = "http://loinc.org"
SNOMED_SYSTEM = "http://snomed.info/sct"
UCUM_SYSTEM = "http://unitsofmeasure.org"

_BP_MED_TEXT_RE = re.compile(
    r"\b(amlodipine?|lisinopril|enalapril|ramipril|captopril|losartan|valsartan|candesartan|telmisartan|bisoprolol|metoprolol|atenolol|hydrochlorothiazide|hct|furosemide|spironolactone)\b",
    re.IGNORECASE,
)
_STATIN_TEXT_RE = re.compile(r"\b(atorvastatin|rosuvastatin|simvastatin|pravastatin|fluvastatin|pitavastatin|lovastatin)\b", re.IGNORECASE)
_DM_ICD10_PREFIXES = ("E10", "E11", "E13", "E14")
_PREGNANCY_ICD10_PREFIXES = tuple(f"O{i:02d}" for i in range(100)) + ("Z33", "Z34")
_DM_SNOMED_CODES = {"73211009", "44054006"}


def _parse_iso_datetime(dt_value: str | datetime) -> datetime:
    if isinstance(dt_value, datetime):
        dt = dt_value
    else:
        raw = dt_value.strip()
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        dt = datetime.fromisoformat(raw)
    if dt.tzinfo is None:
        raise ValueError(f"Timezone-naive dateTime rejected by SATUSEHAT validator: {dt_value!r}")
    return dt.astimezone(UTC)


def to_satusehat_utc_datetime(dt_value: str | datetime) -> str:
    """Convert timezone-aware datetime/string to SATUSEHAT UTC+00 (+00:00) >= 2014-06-03."""
    dt_utc = _parse_iso_datetime(dt_value)
    if dt_utc < SATUSEHAT_MIN_DATETIME:
        raise ValueError(
            f"dateTime {dt_utc.isoformat()} is earlier than SATUSEHAT minimum 2014-06-03T00:00:00+00:00"
        )
    return dt_utc.isoformat()


def validate_satusehat_utc_string(dt_str: str) -> datetime:
    """Strictly validate that a FHIR dateTime string is UTC+00 and >= 2014-06-03."""
    raw = dt_str.strip()
    if not (raw.endswith("+00:00") or raw.endswith("Z")):
        raise ValueError(f"SATUSEHAT requires UTC+00 (+00:00 or Z) dateTime; got {dt_str!r}")
    dt_utc = _parse_iso_datetime(raw)
    if dt_utc < SATUSEHAT_MIN_DATETIME:
        raise ValueError(
            f"dateTime {dt_utc.isoformat()} is earlier than SATUSEHAT minimum 2014-06-03T00:00:00+00:00"
        )
    return dt_utc


def validate_satusehat_condition(condition: dict[str, Any]) -> str | None:
    """Validate a single FHIR Condition against SATUSEHAT WHO ICD-10 (2010) rules."""
    for field in ("onsetDateTime", "recordedDate"):
        if condition.get(field):
            to_satusehat_utc_datetime(str(condition[field]))

    codings = condition.get("code", {}).get("coding", [])
    icd10_codes: list[str] = []
    for coding in codings:
        system = str(coding.get("system", "")).strip()
        code = str(coding.get("code", "")).strip().upper()
        if system == US_ICD10_CM_SYSTEM:
            raise ValueError(
                f"US ICD-10-CM ({US_ICD10_CM_SYSTEM}) is rejected; SATUSEHAT requires WHO ICD-10 2010 ({WHO_ICD10_SYSTEM})."
            )
        if system == WHO_ICD10_SYSTEM and code:
            icd10_codes.append(code)

    if len(icd10_codes) > 1:
        raise ValueError(
            f"SATUSEHAT requires strictly 1 ICD-10 code per Condition resource; found {icd10_codes}."
        )
    return icd10_codes[0] if icd10_codes else None


def _compute_age_years(birth_date_str: str, ref_date: date) -> int:
    dob = date.fromisoformat(birth_date_str.strip()[:10])
    age = ref_date.year - dob.year - ((ref_date.month, ref_date.day) < (dob.month, dob.day))
    return age


def _quantity_to_float(obs: dict[str, Any]) -> tuple[float | None, str]:
    vq = obs.get("valueQuantity") or {}
    val = vq.get("value")
    unit = str(vq.get("code") or vq.get("unit") or "").strip()
    return (float(val) if val is not None else None), unit


def _obs_loinc_code(obs: dict[str, Any]) -> str | None:
    for coding in obs.get("code", {}).get("coding", []):
        if coding.get("system") == LOINC_SYSTEM and coding.get("code"):
            return str(coding["code"]).strip()
    return None


def _chol_to_mg_dl(value: float, unit: str) -> float:
    if unit.lower() in {"mmol/l", "mmol/l."}:
        return value / CHOL_MG_TO_MMOL_SI
    return value


def _creatinine_to_mg_dl(value: float, unit: str) -> float:
    u = unit.lower()
    if u in {"umol/l", "µmol/l", "μmol/l"}:
        return umol_l_to_mg_dl(value)
    return value


def _activity_days_to_category(days: float) -> str:
    if days <= 0:
        return "sedentary"
    if days <= 2:
        return "low"
    if days <= 4:
        return "moderate"
    return "high"


def _smoking_snomed_to_status(code: str) -> str:
    if code in {
        SNOMED_SMOKING_CODES["daily"],
        SNOMED_SMOKING_CODES["occasional"],
        SNOMED_SMOKING_CODES["current"],
    }:
        return "current"
    if code == SNOMED_SMOKING_CODES["former"]:
        return "former"
    return "never"


def _extract_medication_text(resource: dict[str, Any]) -> str:
    med = resource.get("medicationCodeableConcept") or {}
    parts = [str(med.get("text", ""))]
    for c in med.get("coding", []):
        parts.append(str(c.get("display", "")))
    return " ".join(parts)


def from_fhir_bundle(
    bundle: dict[str, Any],
    reference_date: datetime | None = None,
) -> tuple[AcuteSymptomFlags, EligibilityContext, Tier1PatientInput | Tier2PatientInput]:
    """Parse a SATUSEHAT-aligned FHIR R4 Bundle into CDSS Layer 0 & Tier 1/2 contracts."""
    if bundle.get("resourceType") != "Bundle":
        raise ValueError("Expected FHIR resourceType 'Bundle'")
    entries = bundle.get("entry")
    if not isinstance(entries, list) or not entries:
        raise ValueError("FHIR Bundle must contain a non-empty 'entry' list")

    ref_dt = (reference_date or datetime.now(UTC)).astimezone(UTC)

    sex: str | None = None
    age_years: int | None = None
    values: dict[str, float] = {}
    height_cm: float | None = None
    weight_kg: float | None = None
    smoking_status = "never"
    physical_activity = "moderate"
    diabetes_hx = False
    family_hx_early_cvd = False
    is_pregnant = False
    bp_meds = False
    statin_use = False
    icd10_codes: list[str] = []

    for entry in entries:
        res = entry.get("resource") or {}
        rtype = res.get("resourceType")

        if rtype == "Patient":
            gender = str(res.get("gender", "")).lower()
            if gender in {"male", "female"}:
                sex = gender
            if res.get("birthDate"):
                age_years = _compute_age_years(str(res["birthDate"]), ref_dt.date())

        elif rtype == "Condition":
            code = validate_satusehat_condition(res)
            if code:
                icd10_codes.append(code)
                if code.startswith(_DM_ICD10_PREFIXES):
                    diabetes_hx = True
                if code.startswith("Z82.4"):
                    family_hx_early_cvd = True
                if code.startswith(_PREGNANCY_ICD10_PREFIXES):
                    is_pregnant = True
            for coding in res.get("code", {}).get("coding", []):
                if coding.get("system") == SNOMED_SYSTEM and str(coding.get("code")) in _DM_SNOMED_CODES:
                    diabetes_hx = True

        elif rtype == "Observation":
            if res.get("effectiveDateTime"):
                to_satusehat_utc_datetime(str(res["effectiveDateTime"]))

            loinc = _obs_loinc_code(res)
            if loinc == LOINC_CODES["bp_panel"]:
                for comp in res.get("component", []):
                    c_code = _obs_loinc_code(comp)
                    c_val, _ = _quantity_to_float(comp)
                    if c_code == LOINC_CODES["sbp"] and c_val is not None:
                        values["sbp_mmhg"] = c_val
                    elif c_code == LOINC_CODES["dbp"] and c_val is not None:
                        values["dbp_mmhg"] = c_val
            elif loinc == LOINC_CODES["sbp"]:
                val, _ = _quantity_to_float(res)
                if val is not None:
                    values["sbp_mmhg"] = val
            elif loinc == LOINC_CODES["dbp"]:
                val, _ = _quantity_to_float(res)
                if val is not None:
                    values["dbp_mmhg"] = val
            elif loinc == LOINC_CODES["bmi"]:
                val, _ = _quantity_to_float(res)
                if val is not None:
                    values["bmi_kg_m2"] = val
            elif loinc == LOINC_CODES["height"]:
                val, unit = _quantity_to_float(res)
                if val is not None:
                    height_cm = val * 100.0 if unit.lower() == "m" else val
            elif loinc == LOINC_CODES["weight"]:
                val, _ = _quantity_to_float(res)
                if val is not None:
                    weight_kg = val
            elif loinc == LOINC_CODES["waist"]:
                val, _ = _quantity_to_float(res)
                if val is not None:
                    values["waist_cm"] = val
            elif loinc == LOINC_CODES["smoking_status"]:
                for coding in res.get("valueCodeableConcept", {}).get("coding", []):
                    if coding.get("system") == SNOMED_SYSTEM and coding.get("code"):
                        smoking_status = _smoking_snomed_to_status(str(coding["code"]))
                        break
            elif loinc == LOINC_CODES["physical_activity_days"]:
                val, _ = _quantity_to_float(res)
                if val is not None:
                    physical_activity = _activity_days_to_category(val)
            elif loinc == LOINC_CODES["total_chol"]:
                val, unit = _quantity_to_float(res)
                if val is not None:
                    values["total_chol_mg_dl"] = _chol_to_mg_dl(val, unit)
            elif loinc == LOINC_CODES["hdl_chol"]:
                val, unit = _quantity_to_float(res)
                if val is not None:
                    values["hdl_chol_mg_dl"] = _chol_to_mg_dl(val, unit)
            elif loinc == LOINC_CODES["hba1c"]:
                val, _ = _quantity_to_float(res)
                if val is not None:
                    values["hba1c_pct"] = val
            elif loinc == LOINC_CODES["creatinine"]:
                val, unit = _quantity_to_float(res)
                if val is not None:
                    values["creatinine_mg_dl"] = _creatinine_to_mg_dl(val, unit)
            elif loinc == LOINC_CODES["egfr_ckdepi2021"]:
                val, _ = _quantity_to_float(res)
                if val is not None:
                    values["egfr_ckdepi2021"] = val
            elif loinc == LOINC_CODES["uacr"]:
                val, _ = _quantity_to_float(res)
                if val is not None:
                    values["uacr_mg_g"] = val
            elif loinc in {LOINC_CODES["ldl_chol_direct"], LOINC_CODES["ldl_chol_calc"]}:
                val, unit = _quantity_to_float(res)
                if val is not None:
                    values["ldl_chol_mg_dl"] = _chol_to_mg_dl(val, unit)
            elif loinc == LOINC_CODES["triglycerides"]:
                val, _ = _quantity_to_float(res)
                if val is not None:
                    values["triglycerides_mg_dl"] = val
            elif loinc == LOINC_CODES["fpg"]:
                val, _ = _quantity_to_float(res)
                if val is not None:
                    values["fpg_mg_dl"] = val

        elif rtype in {"MedicationStatement", "MedicationRequest"}:
            status = str(res.get("status", "active")).lower()
            if status in {"active", "completed"}:
                text = _extract_medication_text(res)
                if _BP_MED_TEXT_RE.search(text):
                    bp_meds = True
                if _STATIN_TEXT_RE.search(text):
                    statin_use = True

    if sex is None or age_years is None:
        raise ValueError("FHIR Bundle must include a Patient resource with gender and birthDate")
    if "bmi_kg_m2" not in values and height_cm and weight_kg:
        values["bmi_kg_m2"] = weight_kg / ((height_cm / 100.0) ** 2)

    missing_t1 = [k for k in ("sbp_mmhg", "dbp_mmhg", "bmi_kg_m2") if k not in values]
    if missing_t1:
        raise ValueError(f"FHIR Bundle missing required Tier 1 observations: {missing_t1}")

    common_kwargs: dict[str, Any] = {
        "age_years": age_years,
        "sex": sex,
        "sbp_mmhg": values["sbp_mmhg"],
        "dbp_mmhg": values["dbp_mmhg"],
        "bmi_kg_m2": values["bmi_kg_m2"],
        "smoking_status": smoking_status,
        "diabetes_hx": diabetes_hx,
        "bp_meds": bp_meds,
        "physical_activity": physical_activity,
        "waist_cm": values.get("waist_cm"),
        "family_hx_early_cvd": family_hx_early_cvd,
    }

    has_tier2 = (
        "total_chol_mg_dl" in values
        and "hdl_chol_mg_dl" in values
        and ("egfr_ckdepi2021" in values or "creatinine_mg_dl" in values)
    )
    if has_tier2:
        patient: Tier1PatientInput | Tier2PatientInput = Tier2PatientInput(
            **common_kwargs,
            total_chol_mg_dl=values["total_chol_mg_dl"],
            hdl_chol_mg_dl=values["hdl_chol_mg_dl"],
            statin_use=statin_use,
            egfr_ckdepi2021=values.get("egfr_ckdepi2021"),
            creatinine_mg_dl=values.get("creatinine_mg_dl"),
            hba1c_pct=values.get("hba1c_pct"),
            uacr_mg_g=values.get("uacr_mg_g"),
            ldl_chol_mg_dl=values.get("ldl_chol_mg_dl"),
            triglycerides_mg_dl=values.get("triglycerides_mg_dl"),
            fpg_mg_dl=values.get("fpg_mg_dl"),
        )
    else:
        patient = Tier1PatientInput(**common_kwargs)

    eligibility = EligibilityContext(
        icd10_codes=icd10_codes,
        is_pregnant=is_pregnant,
    )
    return AcuteSymptomFlags(), eligibility, patient


def to_fhir_risk_assessment(
    result: AssessmentResult,
    patient_ihs: str,
    encounter_id: str,
    practitioner_ihs: str,
    basis_references: list[str] | None = None,
) -> dict[str, Any]:
    """Serialize CDSS v2.0 AssessmentResult to a SATUSEHAT-compliant FHIR R4 RiskAssessment."""
    occ_utc = to_satusehat_utc_datetime(result.timestamp_utc)
    predictions: list[dict[str, Any]] = []

    for est in result.baseline_estimates:
        if not est.applicable:
            continue
        outcome_snomed = SNOMED_OUTCOME_CODES.get(est.outcome, SNOMED_OUTCOME_CODES["total_cvd"])
        outcome_display = {
            "total_cvd": f"{est.engine} {est.variant} Total CVD ({est.region})",
            "ascvd": f"{est.engine} {est.variant} ASCVD",
            "heart_failure": f"{est.engine} {est.variant} Heart Failure",
            "chd": f"{est.engine} {est.variant} Coronary Heart Disease",
            "stroke": f"{est.engine} {est.variant} Stroke",
            "total_cvd_score": f"{est.engine} Risk Score ({est.region})",
        }.get(est.outcome, f"{est.engine} {est.outcome}")

        pred: dict[str, Any] = {
            "outcome": {
                "coding": [
                    {
                        "system": SNOMED_SYSTEM,
                        "code": outcome_snomed,
                        "display": outcome_display,
                    }
                ],
                "text": outcome_display,
            },
            "whenRange": {
                "low": {"value": 0, "unit": "year", "system": UCUM_SYSTEM, "code": "a"},
                "high": {
                    "value": est.horizon_years,
                    "unit": "year",
                    "system": UCUM_SYSTEM,
                    "code": "a",
                },
            },
        }
        if est.risk_pct is not None:
            pred["probabilityDecimal"] = round(est.risk_pct / 100.0, 4)
        if est.risk_category:
            pred["qualitativeRisk"] = {
                "coding": [
                    {
                        "system": "http://terminology.hl7.org/CodeSystem/risk-probability",
                        "code": est.risk_category,
                        "display": est.risk_category,
                    }
                ]
            }
        if est.score_raw is not None:
            pred["rationale"] = f"Raw score: {est.score_raw:.0f}"
        predictions.append(pred)

    # Separate entry for Layer 1B ML (strictly labeled Fatal CVD Mortality ONLY)
    if result.ml_fatal_risk is not None:
        ml = result.ml_fatal_risk
        predictions.append(
            {
                "outcome": {
                    "coding": [
                        {
                            "system": SNOMED_SYSTEM,
                            "code": SNOMED_OUTCOME_CODES["total_cvd"],
                            "display": ml.outcome_label,
                        }
                    ],
                    "text": f"{ml.outcome_label} (NOT Total CVD; {ml.model_name})",
                },
                "probabilityDecimal": round(ml.risk_pct / 100.0, 4),
                "qualitativeRisk": {
                    "coding": [
                        {
                            "system": "http://terminology.hl7.org/CodeSystem/risk-probability",
                            "code": ml.risk_band,
                            "display": ml.risk_band,
                        }
                    ]
                },
                "whenRange": {
                    "low": {"value": 0, "unit": "year", "system": UCUM_SYSTEM, "code": "a"},
                    "high": {"value": ml.horizon_years, "unit": "year", "system": UCUM_SYSTEM, "code": "a"},
                },
                "rationale": ml.calibration_note,
            }
        )

    advisory = result.advisory or {}
    mitigation = advisory.get("follow_up_timeline") or result.gate_decision.escalation_action or result.gate_decision.routing_note

    notes = [{"text": result.disclaimer}]
    if not result.gate_decision.eligible:
        notes.append({"text": f"Gate {result.gate_decision.status}: {result.gate_decision.reason}"})
    for warn in [*result.gate_decision.warnings, *result.ood_warnings]:
        notes.append({"text": f"[{warn.severity.upper()}] {warn.code}: {warn.message}"})

    return {
        "resourceType": "RiskAssessment",
        "id": result.assessment_id,
        "status": "final",
        "subject": {"reference": f"Patient/{patient_ihs}"},
        "encounter": {"reference": f"Encounter/{encounter_id}"},
        "performer": {"reference": f"Practitioner/{practitioner_ihs}"},
        "occurrenceDateTime": occ_utc,
        "method": {
            "text": (
                f"CDSS Primary Care CVD v2.0 ({result.tier}): "
                "AHA PREVENT (Oct 2026) / ESC SCORE2-AP / WHO 2019 SEA / JAKVAS + NHANES Fatal CVD ML"
            )
        },
        "basis": [{"reference": ref} for ref in (basis_references or [])],
        "prediction": predictions,
        "mitigation": mitigation,
        "note": notes,
    }
