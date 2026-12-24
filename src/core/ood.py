"""Out-of-distribution (OOD) and calibration envelope checks without silent clipping."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.core.constants import (
    AGE_JAKVAS_DERIVATION_RANGE,
    BMI_PREVENT_RANGE,
    EGFR_PREVENT_RANGE,
    HBA1C_PREVENT_RANGE,
    HDL_PREVENT_RANGE,
    SBP_PREVENT_CALIBRATED_MAX,
    SBP_RANGE,
    TC_PREVENT_RANGE,
    UACR_PREVENT_RANGE,
)
from src.core.schemas import ClinicalWarning, Tier1PatientInput, Tier2PatientInput

DEFAULT_OOD_ENVELOPE_PATH = Path("data/reference/ood_envelopes.json")


def _load_envelope(envelope_path: Path | None) -> dict[str, Any]:
    path = envelope_path or DEFAULT_OOD_ENVELOPE_PATH
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def check_ood_envelope(
    patient: Tier1PatientInput | Tier2PatientInput,
    envelope_path: Path | None = None,
) -> list[ClinicalWarning]:
    """Check patient values against equation calibration ranges and optional population quantiles.

    Never mutates or clips patient input values.
    """
    envelope = _load_envelope(envelope_path)
    cal = envelope.get("clinical_calibration_bounds", {})
    warnings: list[ClinicalWarning] = []

    sbp_min, sbp_max = tuple(cal.get("sbp_mmhg_prevent_calibrated", [SBP_RANGE[0], SBP_PREVENT_CALIBRATED_MAX]))
    sbp_hard_max = float(cal.get("sbp_mmhg_prevent_hard_max", SBP_RANGE[1]))
    if patient.sbp_mmhg < sbp_min:
        warnings.append(
            ClinicalWarning(
                severity="warning",
                code="OOD_SBP_BELOW_RANGE",
                message=f"SBP {patient.sbp_mmhg:.1f} mmHg di bawah batas kalibrasi {sbp_min:.0f} mmHg (nilai tidak dipotong).",
                field="sbp_mmhg",
            )
        )
    elif patient.sbp_mmhg > sbp_hard_max:
        warnings.append(
            ClinicalWarning(
                severity="critical",
                code="OOD_SBP_ABOVE_200",
                message=f"SBP {patient.sbp_mmhg:.1f} mmHg melebihi batas atas persamaan {sbp_hard_max:.0f} mmHg (nilai tidak dipotong).",
                field="sbp_mmhg",
            )
        )
    elif patient.sbp_mmhg > sbp_max:
        warnings.append(
            ClinicalWarning(
                severity="warning",
                code="OOD_SBP_ABOVE_180",
                message=(
                    f"SBP {patient.sbp_mmhg:.1f} mmHg berada di rentang ekstrapolasi "
                    f"{sbp_max:.0f}–{sbp_hard_max:.0f} mmHg (nilai asli dipertahankan tanpa clipping)."
                ),
                field="sbp_mmhg",
            )
        )

    bmi_min, bmi_max = tuple(cal.get("bmi_kg_m2_prevent", BMI_PREVENT_RANGE))
    if not (bmi_min <= patient.bmi_kg_m2 <= bmi_max):
        warnings.append(
            ClinicalWarning(
                severity="warning",
                code="OOD_BMI_PREVENT_RANGE",
                message=(
                    f"IMT {patient.bmi_kg_m2:.1f} kg/m² di luar rentang kalibrasi PREVENT "
                    f"{bmi_min:.1f}–{bmi_max:.1f} kg/m² (nilai tidak dipotong)."
                ),
                field="bmi_kg_m2",
            )
        )

    jakvas_min, jakvas_max = AGE_JAKVAS_DERIVATION_RANGE
    if isinstance(patient, Tier1PatientInput) and not isinstance(patient, Tier2PatientInput) and patient.age_years > jakvas_max:
        warnings.append(
            ClinicalWarning(
                severity="info",
                code="OOD_JAKVAS_AGE_EXTRAPOLATION",
                message=(
                    f"Usia {patient.age_years} tahun di atas usia derivasi JAKVAS "
                    f"({jakvas_min}–{jakvas_max} tahun); JAKVAS tidak diekstrapolasi diam-diam."
                ),
                field="age_years",
            )
        )

    if isinstance(patient, Tier2PatientInput):
        checks: list[tuple[str, float | None, tuple[float, float], str, str]] = [
            (
                "total_chol_mg_dl",
                patient.total_chol_mg_dl,
                tuple(cal.get("total_chol_mg_dl_prevent", TC_PREVENT_RANGE)),
                "OOD_TC_PREVENT_RANGE",
                "Kolesterol total",
            ),
            (
                "hdl_chol_mg_dl",
                patient.hdl_chol_mg_dl,
                tuple(cal.get("hdl_chol_mg_dl_prevent", HDL_PREVENT_RANGE)),
                "OOD_HDL_PREVENT_RANGE",
                "HDL-C",
            ),
            (
                "egfr_ckdepi2021",
                patient.egfr_ckdepi2021,
                tuple(cal.get("egfr_ckdepi2021_prevent", EGFR_PREVENT_RANGE)),
                "OOD_EGFR_PREVENT_RANGE",
                "eGFR (CKD-EPI 2021)",
            ),
            (
                "hba1c_pct",
                patient.hba1c_pct,
                tuple(cal.get("hba1c_pct_prevent", HBA1C_PREVENT_RANGE)),
                "OOD_HBA1C_PREVENT_RANGE",
                "HbA1c",
            ),
            (
                "uacr_mg_g",
                patient.uacr_mg_g,
                tuple(cal.get("uacr_mg_g_prevent", UACR_PREVENT_RANGE)),
                "OOD_UACR_PREVENT_RANGE",
                "UACR",
            ),
        ]
        for field_name, val, (lo, hi), code, label in checks:
            if val is not None and not (lo <= val <= hi):
                warnings.append(
                    ClinicalWarning(
                        severity="warning",
                        code=code,
                        message=(
                            f"{label} ({val:.2f}) di luar rentang kalibrasi PREVENT "
                            f"{lo}–{hi} (nilai tidak dipotong)."
                        ),
                        field=field_name,
                    )
                )

    # Optional population quantile check (populated in Milestone 3.2 from NHANES 2017-2023)
    quantiles = envelope.get("population_quantiles", {})
    for field_name, bounds in quantiles.items():
        val = getattr(patient, field_name, None)
        if val is None or not isinstance(bounds, dict):
            continue
        p01 = bounds.get("p01")
        p99 = bounds.get("p99")
        if p01 is not None and p99 is not None and not (p01 <= val <= p99):
            warnings.append(
                ClinicalWarning(
                    severity="info",
                    code=f"OOD_POP_TAIL_{field_name.upper()}",
                    message=(
                        f"Nilai {field_name}={val:.2f} berada di luar kuantil p1–p99 "
                        f"populasi referensi ({p01:.2f}–{p99:.2f})."
                    ),
                    field=field_name,
                )
            )

    return warnings
