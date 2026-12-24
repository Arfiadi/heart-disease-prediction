"""ESC SCORE2 Asia-Pacific 10-year CVD risk engine (Hageman et al., Eur Heart J 2024/2025).

Indonesia is classified as a Very High-Risk Region (>=300 CVD deaths per 100,000),
consistent with SCORE2 Asia-Pacific (PMC11842970) and CARMEINA 2026 (PMID: 41307520).
"""

from __future__ import annotations

import math
from typing import Literal

from src.core.constants import AGE_SCORE2_AP_RANGE, CHOL_MG_TO_MMOL_SI
from src.core.schemas import BaselineRiskEstimate, ClinicalWarning, Tier2PatientInput

Score2Region = Literal["Low", "Moderate", "High", "Very high"]

SCORE2_AP_CITATION = (
    "SCORE2 Asia-Pacific Working Group, Eur Heart J 2024/2025 "
    "(doi:10.1093/eurheartj/ehae609; PMC11842970); Indonesia = Very high risk "
    "(CARMEINA 2026, PMID: 41307520)"
)

SCALE1: dict[tuple[Score2Region, Literal["male", "female"]], float] = {
    ("Low", "male"): -0.375229965,
    ("Moderate", "male"): 0.284885676,
    ("High", "male"): 0.778231091,
    ("Very high", "male"): 0.608975204,
    ("Low", "female"): -0.986572446,
    ("Moderate", "female"): 0.08278687,
    ("High", "female"): 0.611474287,
    ("Very high", "female"): 0.502751798,
}

SCALE2: dict[tuple[Score2Region, Literal["male", "female"]], float] = {
    ("Low", "male"): 0.62020875,
    ("Moderate", "male"): 0.778128607,
    ("High", "male"): 0.844985356,
    ("Very high", "male"): 0.679014197,
    ("Low", "female"): 0.536743779,
    ("Moderate", "female"): 0.718980326,
    ("High", "female"): 0.703624072,
    ("Very high", "female"): 0.555577072,
}


def classify_score2_ap_risk(risk_pct: float) -> str:
    """Classify SCORE2-AP 10-year CVD risk percentage into 4 standard categories."""
    if risk_pct < 5.0:
        return "low"
    if risk_pct < 10.0:
        return "moderate"
    if risk_pct < 20.0:
        return "high"
    return "very_high"


def calculate_score2_ap_raw(
    age_years: float,
    sex: Literal["female", "male"],
    smoker: bool | int,
    sbp_mmhg: float,
    total_chol_mmol_l: float,
    hdl_chol_mmol_l: float,
    diabetes: bool | int = 0,
    region: Score2Region = "Very high",
) -> float:
    """Return unrounded 10-year CVD risk percentage from SCORE2 Asia-Pacific."""
    cage = (age_years - 60.0) / 5.0
    csbp = (sbp_mmhg - 120.0) / 20.0
    ctc = total_chol_mmol_l - 6.0
    chdl = (hdl_chol_mmol_l - 1.3) / 0.5
    smk = float(bool(smoker))
    dm = float(bool(diabetes))

    if sex == "male":
        lp = (
            0.3742 * cage
            + 0.6012 * smk
            + 0.2777 * csbp
            + 0.6457 * dm
            + 0.1458 * ctc
            - 0.2698 * chdl
            - 0.0755 * cage * smk
            - 0.0255 * cage * csbp
            - 0.0983 * cage * dm
            - 0.0281 * cage * ctc
            + 0.0426 * cage * chdl
        )
        uncal = 1.0 - (0.9605 ** math.exp(lp))
    elif sex == "female":
        lp = (
            0.4648 * cage
            + 0.7744 * smk
            + 0.3131 * csbp
            + 0.8096 * dm
            + 0.1002 * ctc
            - 0.2606 * chdl
            - 0.1088 * cage * smk
            - 0.0277 * cage * csbp
            - 0.1272 * cage * dm
            - 0.0226 * cage * ctc
            + 0.0613 * cage * chdl
        )
        uncal = 1.0 - (0.9776 ** math.exp(lp))
    else:
        raise ValueError(f"Unsupported sex: {sex!r}")

    scale1 = SCALE1[(region, sex)]
    scale2 = SCALE2[(region, sex)]
    # Numerically stable equivalent of 1 - exp(-exp(s1 + s2 * log(-log(1 - uncal))))
    log_neg_log = math.log(-math.log1p(-uncal))
    calibrated = -math.expm1(-math.exp(scale1 + scale2 * log_neg_log))
    return float(calibrated * 100.0)


def calculate_score2_ap_indonesia(
    patient: Tier2PatientInput,
    region: Score2Region = "Very high",
) -> BaselineRiskEstimate:
    """Compute SCORE2 Asia-Pacific 10-year Total CVD risk for non-diabetic adults aged 40–69."""
    min_age, max_age = AGE_SCORE2_AP_RANGE
    warnings: list[ClinicalWarning] = []

    if patient.diabetes_hx:
        return BaselineRiskEstimate(
            engine="SCORE2-AP",
            variant="lab",
            region=region,
            horizon_years=10,
            outcome="total_cvd",
            risk_pct=None,
            risk_category=None,
            applicable=False,
            in_calibration_range=False,
            citation=SCORE2_AP_CITATION,
            notes=["SCORE2-AP tidak berlaku pada pasien diabetes melitus."],
            warnings=[
                ClinicalWarning(
                    severity="info",
                    code="SCORE2_AP_DIABETES_EXCLUDED",
                    message="SCORE2-AP hanya untuk individu tanpa diabetes melitus.",
                    field="diabetes_hx",
                )
            ],
        )

    if not (min_age <= patient.age_years <= max_age):
        return BaselineRiskEstimate(
            engine="SCORE2-AP",
            variant="lab",
            region=region,
            horizon_years=10,
            outcome="total_cvd",
            risk_pct=None,
            risk_category=None,
            applicable=False,
            in_calibration_range=False,
            citation=SCORE2_AP_CITATION,
            notes=[f"SCORE2-AP berlaku untuk usia {min_age}–{max_age} tahun."],
            warnings=[
                ClinicalWarning(
                    severity="info",
                    code="SCORE2_AP_AGE_OUT_OF_RANGE",
                    message=f"Usia {patient.age_years} tahun di luar rentang SCORE2-AP ({min_age}–{max_age} tahun).",
                    field="age_years",
                )
            ],
        )

    in_cal = True
    if not (100.0 <= patient.sbp_mmhg <= 180.0):
        in_cal = False
        warnings.append(
            ClinicalWarning(
                severity="warning",
                code="SCORE2_AP_SBP_EXTRAPOLATED",
                message=f"SBP {patient.sbp_mmhg:.1f} mmHg di luar rentang grafik tipikal SCORE2-AP (100–180 mmHg).",
                field="sbp_mmhg",
            )
        )

    tc_mmol = patient.total_chol_mg_dl * CHOL_MG_TO_MMOL_SI
    hdl_mmol = patient.hdl_chol_mg_dl * CHOL_MG_TO_MMOL_SI
    risk_pct = calculate_score2_ap_raw(
        age_years=float(patient.age_years),
        sex=patient.sex,
        smoker=patient.smoking_status == "current",
        sbp_mmhg=patient.sbp_mmhg,
        total_chol_mmol_l=tc_mmol,
        hdl_chol_mmol_l=hdl_mmol,
        diabetes=False,
        region=region,
    )

    return BaselineRiskEstimate(
        engine="SCORE2-AP",
        variant="lab",
        region=region,
        horizon_years=10,
        outcome="total_cvd",
        risk_pct=round(risk_pct, 4),
        risk_category=classify_score2_ap_risk(risk_pct),
        applicable=True,
        in_calibration_range=in_cal,
        citation=SCORE2_AP_CITATION,
        notes=[
            "Estimasi Total CVD 10 tahun (fatal + non-fatal) untuk wilayah risiko sangat tinggi (Indonesia).",
            f"Non-HDL: {tc_mmol - hdl_mmol:.2f} mmol/L.",
        ],
        warnings=warnings,
    )
