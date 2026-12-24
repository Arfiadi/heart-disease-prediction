"""WHO 2019 CVD risk models recalibrated for Southeast Asia (Kaptoge et al., Lancet Glob Health 2019).

Source:
- Log hazard ratios & s0: Kaptoge et al., Lancet Glob Health 2019 (PMC7025029), Appendix Table 1.6.
- GBD 2017 recalibration constants/slopes for GBD region 'southeast_asia' and country 'IDN',
  verified against CRAN WHORiskCalculator Stata reference fixtures.
"""

from __future__ import annotations

import math
from typing import Literal

from src.core.constants import AGE_WHO2019_RANGE, CHOL_MG_TO_MMOL_SI
from src.core.schemas import (
    BaselineRiskEstimate,
    ClinicalWarning,
    Tier1PatientInput,
    Tier2PatientInput,
)

WHO2019_CITATION = (
    "WHO CVD Risk Chart Working Group (Kaptoge et al.), Lancet Glob Health 2019; "
    "PMC7025029 (GBD Southeast Asia recalibration)"
)

LAB_COEFS: dict[str, dict[str, dict[str, float]]] = {
    "mi": {
        "male": {
            "age": 0.0719227,
            "chol": 0.2284944,
            "sbp": 0.0132183,
            "diabetes": 0.6410114,
            "smoker": 0.5638109,
            "chol_age": -0.0045806,
            "sbp_age": -0.0001576,
            "diabetes_age": -0.0124966,
            "smoker_age": -0.0182545,
            "s0": 0.9540108,
        },
        "female": {
            "age": 0.1020713,
            "chol": 0.2050377,
            "sbp": 0.015823,
            "diabetes": 1.070358,
            "smoker": 1.053223,
            "chol_age": -0.0051932,
            "sbp_age": -0.0001378,
            "diabetes_age": -0.0234174,
            "smoker_age": -0.0332666,
            "s0": 0.9894159,
        },
    },
    "stroke": {
        "male": {
            "age": 0.0986578,
            "chol": 0.029526,
            "sbp": 0.0222629,
            "diabetes": 0.6268712,
            "smoker": 0.4981217,
            "chol_age": 0.00142,
            "sbp_age": -0.0004147,
            "diabetes_age": -0.026302,
            "smoker_age": -0.0150561,
            "s0": 0.9849257,
        },
        "female": {
            "age": 0.1056632,
            "chol": 0.0257782,
            "sbp": 0.0206278,
            "diabetes": 0.8581998,
            "smoker": 0.7443627,
            "chol_age": -0.0021387,
            "sbp_age": -0.0004897,
            "diabetes_age": -0.0209826,
            "smoker_age": -0.0200822,
            "s0": 0.9890569,
        },
    },
}

NONLAB_COEFS: dict[str, dict[str, dict[str, float]]] = {
    "mi": {
        "male": {
            "age": 0.073593,
            "bmi": 0.0337219,
            "sbp": 0.0133937,
            "smoker": 0.5954767,
            "bmi_age": -0.0010432,
            "sbp_age": -0.0001837,
            "smoker_age": -0.0200831,
            "s0": 0.9544258,
        },
        "female": {
            "age": 0.1049418,
            "bmi": 0.0257616,
            "sbp": 0.016726,
            "smoker": 1.093132,
            "bmi_age": -0.0006537,
            "sbp_age": -0.0001966,
            "smoker_age": -0.0343739,
            "s0": 0.9887124,
        },
    },
    "stroke": {
        "male": {
            "age": 0.097674,
            "bmi": 0.0159518,
            "sbp": 0.0227294,
            "smoker": 0.4999862,
            "bmi_age": -0.0003516,
            "sbp_age": -0.0004374,
            "smoker_age": -0.0153895,
            "s0": 0.984826,
        },
        "female": {
            "age": 0.1046105,
            "bmi": 0.0036406,
            "sbp": 0.0216741,
            "smoker": 0.7399405,
            "bmi_age": -0.0000129,
            "sbp_age": -0.0005311,
            "smoker_age": -0.0203997,
            "s0": 0.9885706,
        },
    },
}

# Tuple format: (chd_cons, chd_slope, stroke_cons, stroke_slope)
RECALIBRATION_PARAMS: dict[tuple[str, str, int, Literal["lab", "nonlab"]], tuple[float, float, float, float]] = {
    ("southeast_asia", "female", 2017, "lab"): (
        -0.4449160099029541,
        0.78449714183807373,
        -0.80225074291229248,
        0.59550052881240845,
    ),
    ("southeast_asia", "female", 2017, "nonlab"): (
        -0.4058023989200592,
        0.81467890739440918,
        -0.71489071846008301,
        0.60943484306335449,
    ),
    ("southeast_asia", "male", 2017, "lab"): (
        -0.16431674361228943,
        1.0927622318267822,
        -0.61451494693756104,
        0.66565757989883423,
    ),
    ("southeast_asia", "male", 2017, "nonlab"): (
        -0.15273956954479218,
        1.1616342067718506,
        -0.65129262208938599,
        0.64423489570617676,
    ),
    # 2010 reference row (used to verify CRAN WHORiskCalculator Stata fixture: IDN, year=2011 -> 2010)
    ("southeast_asia", "female", 2010, "lab"): (
        -0.12288736552000046,
        0.8325650691986084,
        -0.71956294775009155,
        0.58358466625213623,
    ),
    ("southeast_asia", "female", 2010, "nonlab"): (
        -0.084970273077487946,
        0.86147475242614746,
        -0.63053321838378906,
        0.59883362054824829,
    ),
    # Country-level IDN 2017 recalibration parameters
    ("IDN", "female", 2017, "lab"): (
        -0.8170052170753479,
        0.68701940774917603,
        -0.57028412818908691,
        0.60404038429260254,
    ),
    ("IDN", "female", 2017, "nonlab"): (
        -0.78392958641052246,
        0.71599334478378296,
        -0.47040760517120361,
        0.62370175123214722,
    ),
    ("IDN", "male", 2017, "lab"): (
        -0.4336555004119873,
        1.0537213087081909,
        -0.36231866478919983,
        0.73190855979919434,
    ),
    ("IDN", "male", 2017, "nonlab"): (
        -0.37642839550971985,
        1.1467777490615845,
        -0.39308813214302063,
        0.70792758464813232,
    ),
}


def classify_who2019_band(risk_pct: float) -> str:
    """Map WHO 2019 10-year CVD risk percentage to its 5 official color bands."""
    if risk_pct < 5.0:
        return "<5% (green)"
    if risk_pct < 10.0:
        return "5%–<10% (yellow)"
    if risk_pct < 20.0:
        return "10%–<20% (orange)"
    if risk_pct < 30.0:
        return "20%–<30% (red)"
    return ">=30% (dark_red)"


def _submodel_risk(
    coefs: dict[str, float],
    age_c: float,
    sbp_c: float,
    x_c: float,
    x_name: str,
    smoker: float,
    diabetes: float | None = None,
) -> float:
    lp = (
        coefs["age"] * age_c
        + coefs[x_name] * x_c
        + coefs["sbp"] * sbp_c
        + coefs["smoker"] * smoker
        + coefs[f"{x_name}_age"] * x_c * age_c
        + coefs["sbp_age"] * sbp_c * age_c
        + coefs["smoker_age"] * smoker * age_c
    )
    if diabetes is not None:
        lp += coefs["diabetes"] * diabetes + coefs["diabetes_age"] * diabetes * age_c
    return -math.expm1(math.exp(lp) * math.log(coefs["s0"]))


def _recalibrate(prob: float, cons: float, slope: float) -> float:
    return -math.expm1(-math.exp(cons + slope * math.log(-math.log1p(-prob))))


def calculate_who2019_raw(
    age_years: float,
    sex: Literal["female", "male"],
    sbp_mmhg: float,
    smoker: bool | int,
    *,
    variant: Literal["lab", "nonlab"] = "lab",
    total_chol_mmol_l: float | None = None,
    diabetes: bool | int | None = None,
    bmi_kg_m2: float | None = None,
    scope: Literal["southeast_asia", "IDN"] = "southeast_asia",
    year: int = 2017,
) -> float:
    """Return unrounded WHO 2019 10-year CVD risk fraction in [0, 1]."""
    if variant == "lab" and (total_chol_mmol_l is None or diabetes is None):
        raise ValueError("variant='lab' requires total_chol_mmol_l and diabetes")
    if variant == "nonlab" and bmi_kg_m2 is None:
        raise ValueError("variant='nonlab' requires bmi_kg_m2")

    chd_cons, chd_slope, st_cons, st_slope = RECALIBRATION_PARAMS[(scope, sex, year, variant)]
    age_c = age_years - 60.0
    sbp_c = sbp_mmhg - 120.0
    smk = float(bool(smoker))

    if variant == "lab":
        assert total_chol_mmol_l is not None and diabetes is not None
        x_c = total_chol_mmol_l - 6.0
        dm = float(bool(diabetes))
        p_mi = _recalibrate(
            _submodel_risk(LAB_COEFS["mi"][sex], age_c, sbp_c, x_c, "chol", smk, dm),
            chd_cons,
            chd_slope,
        )
        p_st = _recalibrate(
            _submodel_risk(LAB_COEFS["stroke"][sex], age_c, sbp_c, x_c, "chol", smk, dm),
            st_cons,
            st_slope,
        )
    else:
        assert bmi_kg_m2 is not None
        x_c = bmi_kg_m2 - 25.0
        p_mi = _recalibrate(
            _submodel_risk(NONLAB_COEFS["mi"][sex], age_c, sbp_c, x_c, "bmi", smk),
            chd_cons,
            chd_slope,
        )
        p_st = _recalibrate(
            _submodel_risk(NONLAB_COEFS["stroke"][sex], age_c, sbp_c, x_c, "bmi", smk),
            st_cons,
            st_slope,
        )

    return float(1.0 - (1.0 - p_mi) * (1.0 - p_st))


def calculate_who2019_sea_lab(
    patient: Tier2PatientInput,
    scope: Literal["southeast_asia", "IDN"] = "southeast_asia",
    year: int = 2017,
) -> BaselineRiskEstimate:
    """Compute WHO 2019 Laboratory-Based 10-year CVD risk for Southeast Asia (ages 40–74)."""
    min_age, max_age = AGE_WHO2019_RANGE
    if not (min_age <= patient.age_years <= max_age):
        return BaselineRiskEstimate(
            engine="WHO-2019-SEA",
            variant="lab",
            region=scope,
            horizon_years=10,
            outcome="total_cvd",
            risk_pct=None,
            risk_category=None,
            applicable=False,
            in_calibration_range=False,
            citation=WHO2019_CITATION,
            notes=[f"WHO 2019 berlaku untuk usia {min_age}–{max_age} tahun."],
            warnings=[
                ClinicalWarning(
                    severity="info",
                    code="WHO2019_AGE_OUT_OF_RANGE",
                    message=f"Usia {patient.age_years} tahun di luar rentang grafik WHO 2019 ({min_age}–{max_age} tahun).",
                    field="age_years",
                )
            ],
        )

    tc_mmol = patient.total_chol_mg_dl * CHOL_MG_TO_MMOL_SI
    prob = calculate_who2019_raw(
        age_years=float(patient.age_years),
        sex=patient.sex,
        sbp_mmhg=patient.sbp_mmhg,
        smoker=patient.smoking_status == "current",
        variant="lab",
        total_chol_mmol_l=tc_mmol,
        diabetes=patient.diabetes_hx,
        scope=scope,
        year=year,
    )
    risk_pct = prob * 100.0
    return BaselineRiskEstimate(
        engine="WHO-2019-SEA",
        variant="lab",
        region=scope,
        horizon_years=10,
        outcome="total_cvd",
        risk_pct=round(risk_pct, 4),
        risk_category=classify_who2019_band(risk_pct),
        applicable=True,
        in_calibration_range=True,
        citation=WHO2019_CITATION,
        notes=[
            f"Rekalibrasi GBD {year} ({scope}); Total CVD 10 tahun (IM & stroke fatal + non-fatal)."
        ],
    )


def calculate_who2019_sea_nonlab(
    patient: Tier1PatientInput,
    scope: Literal["southeast_asia", "IDN"] = "southeast_asia",
    year: int = 2017,
) -> BaselineRiskEstimate:
    """Compute WHO 2019 Non-Laboratory (BMI-based, no DM variable) 10-year CVD risk (ages 40–74)."""
    min_age, max_age = AGE_WHO2019_RANGE
    if not (min_age <= patient.age_years <= max_age):
        return BaselineRiskEstimate(
            engine="WHO-2019-SEA",
            variant="nonlab",
            region=scope,
            horizon_years=10,
            outcome="total_cvd",
            risk_pct=None,
            risk_category=None,
            applicable=False,
            in_calibration_range=False,
            citation=WHO2019_CITATION,
            notes=[f"WHO 2019 berlaku untuk usia {min_age}–{max_age} tahun."],
            warnings=[
                ClinicalWarning(
                    severity="info",
                    code="WHO2019_AGE_OUT_OF_RANGE",
                    message=f"Usia {patient.age_years} tahun di luar rentang grafik WHO 2019 ({min_age}–{max_age} tahun).",
                    field="age_years",
                )
            ],
        )

    warnings: list[ClinicalWarning] = []
    notes = [
        f"Rekalibrasi GBD {year} ({scope}); model Non-Lab berbasis IMT tanpa variabel diabetes."
    ]
    if patient.diabetes_hx:
        warnings.append(
            ClinicalWarning(
                severity="warning",
                code="WHO2019_NONLAB_NO_DM",
                message=(
                    "WHO 2019 Non-Lab tidak memasukkan status diabetes; prioritaskan JAKVAS "
                    "atau lengkapi pemeriksaan lab Tier 2."
                ),
                field="diabetes_hx",
            )
        )

    prob = calculate_who2019_raw(
        age_years=float(patient.age_years),
        sex=patient.sex,
        sbp_mmhg=patient.sbp_mmhg,
        smoker=patient.smoking_status == "current",
        variant="nonlab",
        bmi_kg_m2=patient.bmi_kg_m2,
        scope=scope,
        year=year,
    )
    risk_pct = prob * 100.0
    return BaselineRiskEstimate(
        engine="WHO-2019-SEA",
        variant="nonlab",
        region=scope,
        horizon_years=10,
        outcome="total_cvd",
        risk_pct=round(risk_pct, 4),
        risk_category=classify_who2019_band(risk_pct),
        applicable=True,
        in_calibration_range=True,
        citation=WHO2019_CITATION,
        notes=notes,
        warnings=warnings,
    )
