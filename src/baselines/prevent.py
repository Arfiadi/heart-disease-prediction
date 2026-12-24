"""Pure-Python AHA PREVENT 2024 engine (including Oct 14, 2026 HbA1c Erratum).

Implements 60 coefficient sets: 3 variants (base, hba1c, uacr) x 2 horizons (10, 30) x
2 sexes x 5 outcomes (total_cvd, ascvd, heart_failure, chd, stroke).
US ZIP SDI variants ('sdi', 'full') are intentionally excluded for Indonesia.
"""

from __future__ import annotations

import math
from typing import Literal

from src.baselines.prevent_coeffs import (
    PREVENT_CITATION,
    PREVENT_COEFFS,
    PREVENT_OUTCOMES,
    PREVENT_VERSION,
    TERM_ORDERS,
)
from src.core.constants import (
    AGE_10YR_RANGE,
    AGE_30YR_RANGE,
    BMI_PREVENT_RANGE,
    CHOL_MG_TO_MMOL_PREVENT,
    EGFR_PREVENT_RANGE,
    HBA1C_PREVENT_RANGE,
    HDL_PREVENT_RANGE,
    SBP_PREVENT_CALIBRATED_MAX,
    SBP_RANGE,
    TC_PREVENT_RANGE,
    UACR_PREVENT_RANGE,
    classify_clinical_risk_tier,
)
from src.core.schemas import BaselineRiskEstimate, ClinicalWarning, Tier2PatientInput

PreventVariant = Literal["base", "hba1c", "uacr"]


def _resolve_variant(
    patient: Tier2PatientInput,
    variant: Literal["auto", "base", "hba1c", "uacr"],
) -> tuple[PreventVariant, list[ClinicalWarning]]:
    warnings: list[ClinicalWarning] = []
    if variant != "auto":
        return variant, warnings

    has_hba1c = patient.hba1c_pct is not None
    has_uacr = patient.uacr_mg_g is not None
    if has_hba1c and has_uacr:
        chosen: PreventVariant = "hba1c" if patient.diabetes_hx else "uacr"
        warnings.append(
            ClinicalWarning(
                severity="info",
                code="PREVENT_FULL_EXCLUDED_INDONESIA",
                message=(
                    "Kedua nilai HbA1c dan UACR tersedia; varian 'full' PREVENT tidak digunakan "
                    "untuk Indonesia karena membutuhkan US ZIP Social Deprivation Index (SDI). "
                    f"Dipilih varian '{chosen}'."
                ),
            )
        )
        return chosen, warnings
    if has_hba1c:
        return "hba1c", warnings
    if has_uacr:
        return "uacr", warnings
    return "base", warnings


def _check_prevent_calibration(patient: Tier2PatientInput) -> tuple[bool, bool, list[ClinicalWarning]]:
    """Return (applicable, in_calibration_range, warnings) without silent clipping."""
    applicable = True
    in_cal = True
    warnings: list[ClinicalWarning] = []

    min_age, max_age = AGE_10YR_RANGE
    if not (min_age <= patient.age_years <= max_age):
        applicable = False
        in_cal = False
        warnings.append(
            ClinicalWarning(
                severity="warning",
                code="PREVENT_AGE_OUT_OF_RANGE",
                message=f"Usia {patient.age_years} tahun di luar rentang PREVENT ({min_age}–{max_age} tahun).",
                field="age_years",
            )
        )

    sbp_min, sbp_hard_max = SBP_RANGE
    if patient.sbp_mmhg < sbp_min or patient.sbp_mmhg > sbp_hard_max:
        applicable = False
        in_cal = False
        warnings.append(
            ClinicalWarning(
                severity="warning",
                code="PREVENT_SBP_OUT_OF_HARD_RANGE",
                message=(
                    f"SBP {patient.sbp_mmhg:.1f} mmHg di luar batas perhitungan PREVENT "
                    f"({sbp_min:.0f}–{sbp_hard_max:.0f} mmHg)."
                ),
                field="sbp_mmhg",
            )
        )
    elif patient.sbp_mmhg > SBP_PREVENT_CALIBRATED_MAX:
        in_cal = False
        warnings.append(
            ClinicalWarning(
                severity="warning",
                code="PREVENT_SBP_EXTRAPOLATED",
                message=(
                    f"SBP {patient.sbp_mmhg:.1f} mmHg melebihi rentang terkalibrasi utama PREVENT "
                    f"({sbp_min:.0f}–{SBP_PREVENT_CALIBRATED_MAX:.0f} mmHg); diekstrapolasi tanpa clipping."
                ),
                field="sbp_mmhg",
            )
        )

    range_checks: list[tuple[str, float | None, tuple[float, float], str]] = [
        ("total_chol_mg_dl", patient.total_chol_mg_dl, TC_PREVENT_RANGE, "Kolesterol total"),
        ("hdl_chol_mg_dl", patient.hdl_chol_mg_dl, HDL_PREVENT_RANGE, "HDL-C"),
        ("bmi_kg_m2", patient.bmi_kg_m2, BMI_PREVENT_RANGE, "IMT"),
        ("egfr_ckdepi2021", patient.egfr_ckdepi2021, EGFR_PREVENT_RANGE, "eGFR"),
        ("hba1c_pct", patient.hba1c_pct, HBA1C_PREVENT_RANGE, "HbA1c"),
        ("uacr_mg_g", patient.uacr_mg_g, UACR_PREVENT_RANGE, "UACR"),
    ]
    for field_name, val, (lo, hi), label in range_checks:
        if val is not None and not (lo <= val <= hi):
            in_cal = False
            warnings.append(
                ClinicalWarning(
                    severity="warning",
                    code=f"PREVENT_{field_name.upper()}_OUT_OF_CAL",
                    message=(
                        f"{label} ({val:.2f}) di luar rentang kalibrasi PREVENT "
                        f"{lo}–{hi}; nilai asli dipertahankan tanpa clipping."
                    ),
                    field=field_name,
                )
            )
    return applicable, in_cal, warnings


def prep_prevent_terms(
    patient: Tier2PatientInput,
    variant: PreventVariant,
    horizon_years: Literal[10, 30],
) -> dict[str, float]:
    """Prepare exact AHA PREVENT transformed terms (matching preventr v0.12.2)."""
    if patient.egfr_ckdepi2021 is None:
        raise ValueError("egfr_ckdepi2021 must be populated before calling prep_prevent_terms")

    age = (float(patient.age_years) - 55.0) / 10.0
    non_hdl_c = (patient.total_chol_mg_dl - patient.hdl_chol_mg_dl) * CHOL_MG_TO_MMOL_PREVENT - 3.5
    hdl_c = (patient.hdl_chol_mg_dl * CHOL_MG_TO_MMOL_PREVENT - 1.3) / 0.3
    sbp_lt_110 = (min(patient.sbp_mmhg, 110.0) - 110.0) / 20.0
    sbp_gte_110 = (max(patient.sbp_mmhg, 110.0) - 130.0) / 20.0
    dm = 1.0 if patient.diabetes_hx else 0.0
    smoking = 1.0 if patient.smoking_status == "current" else 0.0
    bmi_lt_30 = (min(patient.bmi_kg_m2, 30.0) - 25.0) / 5.0
    bmi_gte_30 = (max(patient.bmi_kg_m2, 30.0) - 30.0) / 5.0
    egfr_lt_60 = (min(patient.egfr_ckdepi2021, 60.0) - 60.0) / -15.0
    egfr_gte_60 = (max(patient.egfr_ckdepi2021, 60.0) - 90.0) / -15.0
    bp_tx = 1.0 if patient.bp_meds else 0.0
    statin = 1.0 if patient.statin_use else 0.0

    terms: dict[str, float] = {
        "age": age,
        "non_hdl_c": non_hdl_c,
        "hdl_c": hdl_c,
        "sbp_lt_110": sbp_lt_110,
        "sbp_gte_110": sbp_gte_110,
        "dm": dm,
        "smoking": smoking,
        "bmi_lt_30": bmi_lt_30,
        "bmi_gte_30": bmi_gte_30,
        "egfr_lt_60": egfr_lt_60,
        "egfr_gte_60": egfr_gte_60,
        "bp_tx": bp_tx,
        "statin": statin,
        "bp_tx_sbp_gte_110": bp_tx * sbp_gte_110,
        "statin_non_hdl_c": statin * non_hdl_c,
        "age_non_hdl_c": age * non_hdl_c,
        "age_hdl_c": age * hdl_c,
        "age_sbp_gte_110": age * sbp_gte_110,
        "age_dm": age * dm,
        "age_smoking": age * smoking,
        "age_bmi_gte_30": age * bmi_gte_30,
        "age_egfr_lt_60": age * egfr_lt_60,
        "constant": 1.0,
    }
    if horizon_years == 30:
        terms["age_squared"] = age**2

    if variant == "hba1c":
        # Post Oct 14, 2026 erratum (PMID: 42872321): hba1c_no_dm when dm==0, hba1c_dm when dm==1
        hba1c = patient.hba1c_pct
        terms["hba1c_no_dm"] = (hba1c - 5.3) if (hba1c is not None and dm == 0.0) else 0.0
        terms["hba1c_dm"] = (hba1c - 5.3) if (hba1c is not None and dm == 1.0) else 0.0
        terms["missing_hba1c"] = 1.0 if hba1c is None else 0.0
    elif variant == "uacr":
        uacr = patient.uacr_mg_g
        terms["ln_uacr"] = math.log(uacr) if uacr is not None else 0.0
        terms["missing_uacr"] = 1.0 if uacr is None else 0.0

    return terms


def _logistic_stable(lp: float) -> float:
    if lp >= 0.0:
        z = math.exp(-lp)
        return 1.0 / (1.0 + z)
    z = math.exp(lp)
    return z / (1.0 + z)


def calculate_prevent_raw(
    patient: Tier2PatientInput,
    variant: PreventVariant,
    horizon_years: Literal[10, 30],
    outcome: str = "total_cvd",
) -> float:
    """Return unrounded PREVENT probability in [0, 1] for a specific variant/horizon/outcome."""
    terms = prep_prevent_terms(patient=patient, variant=variant, horizon_years=horizon_years)
    coeffs = PREVENT_COEFFS[(variant, horizon_years, patient.sex, outcome)]
    order = TERM_ORDERS[(variant, horizon_years)]
    lp = sum(coeffs[name] * terms[name] for name in order)
    return _logistic_stable(lp)


def calculate_prevent(
    patient: Tier2PatientInput,
    variant: Literal["auto", "base", "hba1c", "uacr"] = "auto",
    include_30yr: bool = True,
) -> list[BaselineRiskEstimate]:
    """Compute AHA PREVENT 10-year (and 30-year for ages 30–59) Total CVD and sub-outcomes."""
    resolved_variant, variant_warnings = _resolve_variant(patient, variant)
    applicable, in_cal, cal_warnings = _check_prevent_calibration(patient)
    base_warnings = [*variant_warnings, *cal_warnings]

    estimates: list[BaselineRiskEstimate] = []
    horizons: list[Literal[10, 30]] = [10, 30] if include_30yr else [10]

    for horizon in horizons:
        if horizon == 30 and patient.age_years > AGE_30YR_RANGE[1]:
            estimates.append(
                BaselineRiskEstimate(
                    engine="AHA-PREVENT",
                    variant=resolved_variant,
                    region="US (External Reference)",
                    horizon_years=30,
                    outcome="total_cvd",
                    risk_pct=None,
                    risk_category=None,
                    applicable=False,
                    in_calibration_range=False,
                    citation=PREVENT_CITATION,
                    notes=[
                        f"{PREVENT_VERSION}. Estimasi 30 tahun dibatasi untuk usia "
                        f"{AGE_30YR_RANGE[0]}–{AGE_30YR_RANGE[1]} tahun."
                    ],
                    warnings=[
                        ClinicalWarning(
                            severity="info",
                            code="PREVENT_30YR_SUPPRESSED_AGE",
                            message=(
                                f"Usia {patient.age_years} tahun > {AGE_30YR_RANGE[1]} tahun: "
                                "estimasi risiko 30 tahun disembunyikan sesuai panduan AHA PREVENT."
                            ),
                            field="age_years",
                        )
                    ],
                )
            )
            continue

        if not applicable:
            estimates.append(
                BaselineRiskEstimate(
                    engine="AHA-PREVENT",
                    variant=resolved_variant,
                    region="US (External Reference)",
                    horizon_years=horizon,
                    outcome="total_cvd",
                    risk_pct=None,
                    risk_category=None,
                    applicable=False,
                    in_calibration_range=False,
                    citation=PREVENT_CITATION,
                    notes=[f"{PREVENT_VERSION}. Input di luar batas valid perhitungan."],
                    warnings=base_warnings,
                )
            )
            continue

        for outcome in PREVENT_OUTCOMES:
            prob = calculate_prevent_raw(
                patient=patient,
                variant=resolved_variant,
                horizon_years=horizon,
                outcome=outcome,
            )
            risk_pct = prob * 100.0
            cat = (
                classify_clinical_risk_tier(risk_pct)
                if horizon == 10 and outcome == "total_cvd"
                else None
            )
            estimates.append(
                BaselineRiskEstimate(
                    engine="AHA-PREVENT",
                    variant=resolved_variant,
                    region="US (External Reference)",
                    horizon_years=horizon,
                    outcome=outcome,
                    risk_pct=round(risk_pct, 4),
                    risk_category=cat,
                    applicable=True,
                    in_calibration_range=in_cal,
                    citation=PREVENT_CITATION,
                    notes=[
                        f"{PREVENT_VERSION}.",
                        "Total CVD (fatal + non-fatal) berbasis kohort AS; gunakan bersama SCORE2-AP/WHO SEA untuk konteks Indonesia.",
                    ],
                    warnings=base_warnings if outcome == "total_cvd" else [],
                )
            )

    return estimates
