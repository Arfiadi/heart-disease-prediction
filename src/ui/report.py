"""Clean plain-text (.txt) clinical summary and SATUSEHAT FHIR R4 RiskAssessment export helpers."""

from __future__ import annotations

import json
import re

from src.core.schemas import AssessmentResult, Tier1PatientInput, Tier2PatientInput
from src.services.fhir_mapper import to_fhir_risk_assessment

_MD_BOLD_ITALIC_RE = re.compile(r"(\*\*|__|\*|_|`)")
_MD_HEADING_RE = re.compile(r"^\s*#{1,6}\s+", re.MULTILINE)
_MD_QUOTE_RE = re.compile(r"^\s*>\s*", re.MULTILINE)
_MD_RULE_RE = re.compile(r"^\s*[-*_]{3,}\s*$", re.MULTILINE)


def strip_markdown(text: str) -> str:
    """Remove raw Markdown syntax so downloaded .txt reports remain clean and readable."""
    cleaned = _MD_HEADING_RE.sub("", text)
    cleaned = _MD_QUOTE_RE.sub("", cleaned)
    cleaned = _MD_RULE_RE.sub("", cleaned)
    cleaned = _MD_BOLD_ITALIC_RE.sub("", cleaned)
    return cleaned.strip()


def generate_clinical_report_v2(
    patient: Tier1PatientInput | Tier2PatientInput,
    result: AssessmentResult,
) -> str:
    """Generate a clean plain-text clinical screening report (zero raw Markdown)."""
    lines: list[str] = [
        "================================================================",
        "RINGKASAN SKRINING RISIKO KARDIOVASKULAR PRIMER (CDSS v2.0)",
        "================================================================",
        f"ID Asesmen   : {result.assessment_id}",
        f"Waktu (UTC)  : {result.timestamp_utc}",
        f"Mode Skrining: {result.tier.upper()} ({'Lab-Enhanced' if result.tier == 'tier2' else 'Lab-Free'})",
        f"Status Gate  : {result.gate_decision.status}",
        "",
        "--- PARAMETER INPUT AKTIF (T0) ---",
        f"Usia                   : {patient.age_years} tahun",
        f"Jenis Kelamin          : {'Laki-laki' if patient.sex == 'male' else 'Perempuan'}",
        f"Tekanan Darah          : {patient.sbp_mmhg:.0f}/{patient.dbp_mmhg:.0f} mmHg",
        f"IMT                    : {patient.bmi_kg_m2:.1f} kg/m2",
        f"Lingkar Perut          : {f'{patient.waist_cm:.1f} cm' if patient.waist_cm is not None else 'Tidak dicatat'}",
        f"Status Merokok         : {patient.smoking_status}",
        f"Riwayat Diabetes       : {'Ya' if patient.diabetes_hx else 'Tidak'}",
        f"Obat Antihipertensi    : {'Ya' if patient.bp_meds else 'Tidak'}",
        f"Aktivitas Fisik        : {patient.physical_activity}",
        f"Riwayat Keluarga PJK   : {'Ya' if patient.family_hx_early_cvd else 'Tidak'}",
    ]

    if isinstance(patient, Tier2PatientInput):
        lines.extend(
            [
                f"Kolesterol Total       : {patient.total_chol_mg_dl:.1f} mg/dL",
                f"HDL-C                  : {patient.hdl_chol_mg_dl:.1f} mg/dL",
                f"Penggunaan Statin      : {'Ya' if patient.statin_use else 'Tidak'}",
                f"eGFR (CKD-EPI 2021)    : {patient.egfr_ckdepi2021:.1f} mL/min/1.73m2"
                if patient.egfr_ckdepi2021 is not None
                else "eGFR (CKD-EPI 2021)    : -",
                f"HbA1c                  : {f'{patient.hba1c_pct:.1f}%' if patient.hba1c_pct is not None else 'Tidak tersedia'}",
                f"UACR                   : {f'{patient.uacr_mg_g:.1f} mg/g' if patient.uacr_mg_g is not None else 'Tidak tersedia'}",
            ]
        )

    all_warnings = [*result.gate_decision.warnings, *result.ood_warnings]
    if all_warnings:
        lines.extend(["", "--- PERINGATAN KLINIS & OOD ---"])
        for w in all_warnings:
            lines.append(f"- [{w.severity.upper()}] {w.code}: {strip_markdown(w.message)}")

    if not result.gate_decision.eligible:
        lines.extend(
            [
                "",
                "--- TINDAK LANJUT GATE LAYER 0 ---",
                strip_markdown(result.gate_decision.reason),
            ]
        )
        if result.gate_decision.escalation_action:
            lines.append(strip_markdown(result.gate_decision.escalation_action))
        if result.gate_decision.routing_note:
            lines.append(f"Jalur rujukan: {strip_markdown(result.gate_decision.routing_note)}")
    else:
        lines.extend(["", "--- A. ESTIMASI TOTAL CVD 10 TAHUN (FATAL + NON-FATAL) ---"])
        for est in result.baseline_estimates:
            if not est.applicable:
                continue
            if est.outcome == "total_cvd" and est.horizon_years == 10 and est.risk_pct is not None:
                lines.append(
                    f"- {est.engine} ({est.variant}, {est.region}): {est.risk_pct:.1f}% "
                    f"[{est.risk_category or '-'}]"
                )
            elif est.engine == "JAKVAS" and est.score_raw is not None:
                lines.append(
                    f"- JAKVAS ({est.region}): skor {est.score_raw:.0f} [{est.risk_category or '-'}]"
                )

        if result.ml_fatal_risk is not None:
            ml = result.ml_fatal_risk
            lines.extend(
                [
                    "",
                    "--- B. ESTIMASI 10-YEAR FATAL CVD MORTALITY (NHANES ML) ---",
                    f"Catatan Semantik: {ml.outcome_label} (BUKAN Total CVD)",
                    f"Model           : {ml.model_name} (v{ml.model_version})",
                    f"Probabilitas    : {ml.risk_pct:.2f}% [{ml.risk_band}]",
                ]
            )

        if result.what_if_scenarios:
            lines.extend(["", "--- C. SIMULASI INTERVENSI TERMODIFIKASI (WHAT-IF) ---"])
            for s in result.what_if_scenarios:
                lines.append(
                    f"- {strip_markdown(s.label)} [{s.engine_used}]: "
                    f"{s.baseline_risk_pct:.2f} -> {s.projected_risk_pct:.2f} "
                    f"(penurunan {s.abs_reduction_pct:.2f})"
                )

        advisory = result.advisory or {}
        if advisory:
            lines.extend(
                [
                    "",
                    "--- D. REKOMENDASI PEDOMAN BERSITASI ---",
                    f"Sumber AI/Rule : {advisory.get('source')} ({advisory.get('model_name')})",
                    f"Ringkasan      : {strip_markdown(str(advisory.get('summary', '')))}",
                    f"Jadwal Kontrol : {strip_markdown(str(advisory.get('follow_up_timeline', '')))}",
                ]
            )
            if advisory.get("contraindication_flags"):
                lines.append("Kontraindikasi : " + ", ".join(advisory["contraindication_flags"]))
            for rec in advisory.get("guideline_recommendations", []):
                lines.append(
                    f"- [{rec['citation_id']} | Class {rec['rec_class']} / LOE {rec['evidence_level']}] "
                    f"{strip_markdown(rec['recommendation'])}"
                )
            for rf in advisory.get("red_flag_reminders", []):
                lines.append(f"  Tanda Bahaya: {strip_markdown(rf)}")

    lines.extend(
        [
            "",
            "================================================================",
            "DISCLAIMER MEDIS:",
            strip_markdown(result.disclaimer),
            "================================================================",
        ]
    )
    return "\n".join(lines) + "\n"


def generate_fhir_report_json(
    result: AssessmentResult,
    patient_ihs: str = "P00000000",
    encounter_id: str = "ENC-LOCAL-001",
    practitioner_ihs: str = "N00000000",
) -> str:
    """Export assessment result as pretty-printed SATUSEHAT FHIR R4 RiskAssessment JSON."""
    payload = to_fhir_risk_assessment(
        result=result,
        patient_ihs=patient_ihs,
        encounter_id=encounter_id,
        practitioner_ihs=practitioner_ihs,
    )
    return json.dumps(payload, indent=2, ensure_ascii=False)
