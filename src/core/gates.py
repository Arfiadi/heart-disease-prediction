"""Layer 0: Deterministic eligibility, acute red-flag safety bypass, and severe HTN gates."""

from __future__ import annotations

from src.core.constants import (
    AGE_10YR_RANGE,
    DBP_SEVERE_HTN,
    PNPK_SKA_CITATION,
    SBP_SEVERE_HTN,
    SECONDARY_PREVENTION_ICD10_PREFIXES,
)
from src.core.schemas import (
    AcuteSymptomFlags,
    ClinicalWarning,
    EligibilityContext,
    GateDecision,
    Tier1PatientInput,
    Tier2PatientInput,
)


def _find_secondary_prevention_codes(icd10_codes: list[str]) -> list[str]:
    """Return normalized ICD-10 codes matching secondary prevention exclusion prefixes."""
    matched: list[str] = []
    for raw_code in icd10_codes:
        code = raw_code.strip().upper()
        if not code:
            continue
        for prefix in SECONDARY_PREVENTION_ICD10_PREFIXES:
            # Exact match or valid sub-code prefix (e.g., I21 matches I21 and I21.9;
            # Z95.1 matches Z95.1 and Z95.10, while Z95.0 does not match Z95.1).
            if code == prefix or (
                code.startswith(prefix)
                and (
                    len(prefix) >= 5
                    or code[len(prefix) : len(prefix) + 1] in {".", ""}
                )
            ):
                matched.append(code)
                break
    return matched


def evaluate_eligibility_and_safety(
    acute_flags: AcuteSymptomFlags,
    eligibility: EligibilityContext,
    patient: Tier1PatientInput | Tier2PatientInput,
) -> GateDecision:
    """Evaluate acute SKA safety bypass, exclusions, and severe hypertension alerts."""
    if acute_flags.has_red_flag:
        active_flags = [
            name
            for name, val in (
                ("nyeri dada akut >15 menit", acute_flags.acute_chest_pain_gt_15m),
                ("sesak napas saat istirahat", acute_flags.dyspnea_at_rest),
                ("keringat dingin", acute_flags.diaphoresis),
                ("sinkop", acute_flags.syncope),
                ("instabilitas hemodinamik", acute_flags.hemodynamic_instability),
            )
            if val
        ]
        return GateDecision(
            status="bypass_acute_ska",
            eligible=False,
            reason=(
                "Terdeteksi tanda bahaya akut (red-flag SKA): "
                + ", ".join(active_flags)
                + ". Seluruh kalkulator risiko preventif dan LLM dihentikan."
            ),
            escalation_action=(
                f"Segera lakukan protokol kegawatdaruratan sesuai {PNPK_SKA_CITATION}: "
                "rujuk/evaluasi IGD segera, rekam EKG 12-sadapan ≤10 menit, dan "
                "pemeriksaan hs-cTn serial."
            ),
            routing_note="Emergency Pathway — Acute Coronary Syndrome (SKA)",
            warnings=[
                ClinicalWarning(
                    severity="critical",
                    code="ACUTE_SKA_BYPASS",
                    message=(
                        "Red-flag SKA aktif: jangan gunakan skor risiko primer; "
                        f"ikuti {PNPK_SKA_CITATION} (EKG 12-sadapan ≤10 menit & hs-cTn serial)."
                    ),
                )
            ],
        )

    matched_icd10 = _find_secondary_prevention_codes(eligibility.icd10_codes)
    if eligibility.prior_cvd_history or matched_icd10:
        detail = (
            f"kode ICD-10 eksklusi: {', '.join(matched_icd10)}"
            if matched_icd10
            else "riwayat penyakit kardiovaskular sebelumnya"
        )
        return GateDecision(
            status="oos_secondary_prevention",
            eligible=False,
            reason=f"Pasien termasuk populasi pencegahan sekunder ({detail}).",
            routing_note=(
                "Pencegahan Sekunder (Very High Risk otomatis) — gunakan pedoman "
                "tata laksana penyakit kardiovaskular terkonfirmasi, bukan kalkulator primer."
            ),
            warnings=[
                ClinicalWarning(
                    severity="warning",
                    code="OOS_SECONDARY_PREVENTION",
                    message="Kalkulator risiko primer tidak berlaku untuk pencegahan sekunder.",
                )
            ],
        )

    if eligibility.chronic_stable_chest_pain:
        return GateDecision(
            status="oos_chronic_chest_pain",
            eligible=False,
            reason="Pasien memiliki keluhan nyeri dada kronik stabil (bukan skrining asimtomatik).",
            routing_note=(
                "Alihkan ke jalur evaluasi sindrom koroner kronik: ESC 2024 RF-CL "
                "/ PNPK Sindrom Koroner Kronik (SKK)."
            ),
            warnings=[
                ClinicalWarning(
                    severity="warning",
                    code="OOS_CHRONIC_CHEST_PAIN",
                    message="Gunakan jalur ESC 2024 RF-CL / PNPK SKK untuk nyeri dada kronik stabil.",
                )
            ],
        )

    min_age, max_age = AGE_10YR_RANGE
    oos_reasons: list[str] = []
    if patient.age_years < min_age or patient.age_years > max_age:
        oos_reasons.append(f"usia {patient.age_years} tahun di luar rentang {min_age}–{max_age} tahun")
    if eligibility.is_pregnant:
        oos_reasons.append("kehamilan")
    if eligibility.congenital_or_severe_valvular_hd:
        oos_reasons.append("penyakit jantung kongenital atau katup berat")

    if oos_reasons:
        return GateDecision(
            status="oos_population",
            eligible=False,
            reason="Di luar populasi target CDSS primer: " + "; ".join(oos_reasons) + ".",
            routing_note="Lakukan evaluasi klinis individual sesuai pedoman spesialistik terkait.",
            warnings=[
                ClinicalWarning(
                    severity="warning",
                    code="OOS_POPULATION",
                    message="Populasi di luar cakupan persamaan risiko primer v2.0.",
                )
            ],
        )

    warnings: list[ClinicalWarning] = []
    if patient.sbp_mmhg > SBP_SEVERE_HTN or patient.dbp_mmhg > DBP_SEVERE_HTN:
        warnings.append(
            ClinicalWarning(
                severity="critical",
                code="SEVERE_HTN_ALERT",
                message=(
                    f"Hipertensi berat terdeteksi (TD {patient.sbp_mmhg:.0f}/"
                    f"{patient.dbp_mmhg:.0f} mmHg; ambang >180/120 mmHg). "
                    "Evaluasi kerusakan organ target dan tata laksana tekanan darah segera "
                    "diperlukan sebelum mengandalkan stratifikasi preventif rutin."
                ),
                field="sbp_mmhg" if patient.sbp_mmhg > SBP_SEVERE_HTN else "dbp_mmhg",
            )
        )

    is_tier2 = isinstance(patient, Tier2PatientInput)
    return GateDecision(
        status="eligible_tier2" if is_tier2 else "eligible_tier1",
        eligible=True,
        reason=(
            "Pasien eligibel untuk skrining risiko kardiovaskular primer "
            + ("Tier 2 (Lab-Enhanced)." if is_tier2 else "Tier 1 (Lab-Free).")
        ),
        warnings=warnings,
    )
