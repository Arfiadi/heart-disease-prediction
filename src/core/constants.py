"""Domain constants, clinical ranges, exclusions, and terminology codes for CDSS v2.0."""

from __future__ import annotations

# Valid age ranges (years) per engine
AGE_10YR_RANGE: tuple[int, int] = (30, 79)
AGE_30YR_RANGE: tuple[int, int] = (30, 59)
AGE_SCORE2_AP_RANGE: tuple[int, int] = (40, 69)
AGE_WHO2019_RANGE: tuple[int, int] = (40, 74)
AGE_JAKVAS_DERIVATION_RANGE: tuple[int, int] = (25, 64)

# Clinical & equation calibration ranges (no silent clipping)
SBP_RANGE: tuple[float, float] = (90.0, 200.0)
SBP_PREVENT_CALIBRATED_MAX: float = 180.0
SBP_SEVERE_HTN: float = 180.0
DBP_SEVERE_HTN: float = 120.0

TC_PREVENT_RANGE: tuple[float, float] = (130.0, 320.0)
HDL_PREVENT_RANGE: tuple[float, float] = (20.0, 100.0)
BMI_PREVENT_RANGE: tuple[float, float] = (18.5, 39.9)
EGFR_PREVENT_RANGE: tuple[float, float] = (15.0, 140.0)
HBA1C_PREVENT_RANGE: tuple[float, float] = (4.5, 15.0)
UACR_PREVENT_RANGE: tuple[float, float] = (0.1, 25000.0)

# Unit conversion factors
# Exact preventr conversion constant for parity with CRAN preventr >= 0.12.2
CHOL_MG_TO_MMOL_PREVENT: float = 0.02586
# Standard SI conversion factor for SCORE2-AP and WHO 2019
CHOL_MG_TO_MMOL_SI: float = 1.0 / 38.67
SCR_UMOL_TO_MG: float = 1.0 / 88.4

# SATUSEHAT WHO ICD-10 (2010) secondary prevention exclusion prefixes
SECONDARY_PREVENTION_ICD10_PREFIXES: tuple[str, ...] = (
    "I20",
    "I21",
    "I22",
    "I23",
    "I24",
    "I25",
    "I50",
    "I60",
    "I61",
    "I62",
    "I63",
    "I64",
    "I65",
    "I66",
    "I67",
    "I68",
    "I69",
    "I70",
    "I71",
    "I72",
    "I73",
    "Z95.1",
    "Z95.5",
)

# Downstream diagnostic features explicitly banned from primary prevention T0 inputs
BANNED_DOWNSTREAM_FEATURES: frozenset[str] = frozenset(
    {
        "ca",
        "thal",
        "oldpeak",
        "slope",
        "exang",
        "thalach",
        "hs_ctn",
        "ccta_stenosis",
    }
)

# 4-tier preventive clinical action thresholds (% 10-year Total CVD risk)
RISK_TIER_THRESHOLDS: dict[str, tuple[float, float]] = {
    "low": (0.0, 5.0),
    "borderline": (5.0, 7.5),
    "intermediate": (7.5, 20.0),
    "high": (20.0, 100.0),
}

# Verified clinical guideline citations
PNPK_SKA_CITATION = "Kepmenkes HK.01.07/MENKES/876/2026 (PNPK SKA)"

# Verified SATUSEHAT HL7 FHIR R4 terminology constants
EGFR_LOINC = "98979-8"
LOINC_CODES: dict[str, str] = {
    "bp_panel": "85354-9",
    "sbp": "8480-6",
    "dbp": "8462-4",
    "height": "8302-2",
    "weight": "29463-7",
    "bmi": "39156-5",
    "waist": "8280-0",
    "smoking_status": "72166-2",
    "physical_activity_days": "89555-7",
    "physical_activity_minutes": "68516-4",
    "total_chol": "2093-3",
    "hdl_chol": "2085-9",
    "ldl_chol_direct": "18262-6",
    "ldl_chol_calc": "13457-7",
    "non_hdl_chol": "43396-1",
    "triglycerides": "2571-8",
    "fpg": "1558-6",
    "hba1c": "4548-4",
    "creatinine": "2160-0",
    "egfr_ckdepi2021": EGFR_LOINC,
    "uacr": "9318-7",
}

SNOMED_SMOKING_CODES: dict[str, str] = {
    "daily": "449868002",
    "occasional": "428041000124106",
    "current": "77176002",
    "former": "8517006",
    "never": "266919005",
    "unknown": "266927001",
}

SNOMED_OUTCOME_CODES: dict[str, str] = {
    "total_cvd": "49601007",
    "heart_failure": "84114007",
    "stroke": "230690007",
}


def classify_clinical_risk_tier(risk_pct: float) -> str:
    """Map a 10-year Total CVD risk percentage to the 4-tier preventive action scale."""
    if risk_pct < 5.0:
        return "low"
    if risk_pct < 7.5:
        return "borderline"
    if risk_pct < 20.0:
        return "intermediate"
    return "high"
