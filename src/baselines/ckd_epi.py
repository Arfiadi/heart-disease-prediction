"""CKD-EPI 2021 race-free eGFR equation (Inker et al., NEJM 2021; LOINC 98979-8)."""

from __future__ import annotations

from typing import Literal

from src.core.constants import SCR_UMOL_TO_MG


def umol_l_to_mg_dl(creatinine_umol_l: float) -> float:
    """Convert serum creatinine from µmol/L to mg/dL."""
    if creatinine_umol_l <= 0:
        raise ValueError("creatinine_umol_l must be strictly positive")
    return creatinine_umol_l * SCR_UMOL_TO_MG


def compute_egfr_ckdepi_2021(
    creatinine_mg_dl: float,
    age_years: int,
    sex: Literal["female", "male"],
    round_int: bool = True,
) -> float:
    """Compute race-free eGFR (mL/min/1.73m²) using the CKD-EPI 2021 creatinine equation.

    Reference: Inker LA et al., N Engl J Med 2021;385:1737-1749 (PMID: 34554658).
    """
    if creatinine_mg_dl <= 0:
        raise ValueError("creatinine_mg_dl must be strictly positive")
    if age_years <= 0:
        raise ValueError("age_years must be strictly positive")

    if sex == "female":
        kappa, alpha, sex_factor = 0.7, -0.241, 1.012
    elif sex == "male":
        kappa, alpha, sex_factor = 0.9, -0.302, 1.000
    else:
        raise ValueError(f"Unsupported sex: {sex!r}")

    ratio = creatinine_mg_dl / kappa
    egfr = 142.0 * (min(ratio, 1.0) ** alpha) * (max(ratio, 1.0) ** -1.200) * (0.9938**age_years) * sex_factor
    return float(round(egfr)) if round_int else float(egfr)
