"""Guideline-grounded clinical advisory service (Gemini 3.8 Flash + deterministic fallback).

Security & clinical integrity rules:
- Sends API key ONLY in `x-goog-api-key` header (never in URL query parameters).
- Never mutates global `os.environ` from `.env` or `st.secrets`.
- Enforces UU PDP Ps. 56 Zero-PII gate before building any external LLM payload.
- Validates Pydantic output schema, RAG citation grounding, severe-HTN contraindications,
  and prescriptive drug-dosing prohibitions; degrades safely on any failure.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field

from src.core.constants import DBP_SEVERE_HTN, PNPK_SKA_CITATION, SBP_SEVERE_HTN
from src.core.schemas import (
    BaselineRiskEstimate,
    MLFatalRiskEstimate,
    RiskTier,
    Tier1PatientInput,
    Tier2PatientInput,
    WhatIfScenario,
)
from src.rag.retriever import GuidelineChunk

logger = logging.getLogger(__name__)

DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
PLACEHOLDER_KEYS = frozenset(
    {
        "",
        "your_gemini_api_key_here",
        "your_google_gemini_api_key_here",
        "dummy_invalid_key",
        "changeme",
    }
)
FORBIDDEN_PII_KEYS = frozenset(
    {
        "name",
        "patient_name",
        "full_name",
        "nik",
        "ktp",
        "rm",
        "mrn",
        "medical_record_number",
        "dob",
        "birth_date",
        "address",
        "phone",
        "email",
        "ihs_id",
        "patient_ihs",
    }
)

_VIGOROUS_EXERCISE_RE = re.compile(
    r"\b(hiit|olahraga berat|intensitas tinggi|angkat beban berat|lari cepat|sprint|maraton)\b",
    re.IGNORECASE,
)
_NEGATION_RE = re.compile(
    r"\b(hindari|jangan|tunda|dilarang|tidak dianjurkan|bukan|menghindari|menunda)\b",
    re.IGNORECASE,
)
_DRUG_DOSE_RE = re.compile(
    r"\b("
    r"atorvastatin|rosuvastatin|simvastatin|pravastatin|ezetimibe|"
    r"amlodipine|amlodipin|lisinopril|ramipril|captopril|enalapril|"
    r"losartan|valsartan|candesartan|telmisartan|irbesartan|"
    r"hydrochlorothiazide|hct|chlorthalidone|bisoprolol|metoprolol|atenolol|"
    r"aspirin|clopidogrel|metformin|empagliflozin|dapagliflozin|semaglutide"
    r")\s+\d+(?:[.,]\d+)?\s*(?:mg|mcg)\b",
    re.IGNORECASE,
)

ADVISORY_DISCLAIMER = (
    "Rekomendasi ini ditujukan sebagai alat bantu keputusan klinis (CDSS) bagi tenaga kesehatan "
    "(HCP-facing) berbasis pedoman publik — bukan diagnosis maupun resep otomatis."
)


class GuidelineRecommendationItem(BaseModel):
    """Single guideline-cited actionable recommendation."""

    citation_id: str
    title: str
    recommendation: str
    rec_class: str
    evidence_level: str


class ClinicalAdvisoryOutput(BaseModel):
    """Validated structured advisory output returned by Gemini or deterministic fallback."""

    source: Literal["gemini", "deterministic_fallback"]
    model_name: str
    citations_verified: bool
    risk_tier: RiskTier
    tier_mode: Literal["tier1", "tier2"]
    summary: str
    guideline_recommendations: list[GuidelineRecommendationItem]
    follow_up_timeline: str
    red_flag_reminders: list[str]
    contraindication_flags: list[str]
    abstention_note: str | None = None
    disclaimer: str = ADVISORY_DISCLAIMER
    retrieved_chunk_ids: list[str] = Field(default_factory=list)
    prompt_hash: str = ""


def resolve_gemini_api_key(explicit_key: str | None = None) -> str | None:
    """Resolve Gemini API key without mutating global os.environ."""
    candidates: list[str | None] = [explicit_key, os.getenv("GEMINI_API_KEY")]

    env_path = Path(".env")
    if env_path.exists():
        try:
            from dotenv import dotenv_values

            vals = dotenv_values(env_path)
            candidates.append(vals.get("GEMINI_API_KEY"))
        except Exception:
            pass

    try:
        import streamlit as st

        if hasattr(st, "secrets") and "GEMINI_API_KEY" in st.secrets:
            candidates.append(str(st.secrets["GEMINI_API_KEY"]))
    except Exception:
        pass

    for raw in candidates:
        if raw is None:
            continue
        cleaned = raw.strip()
        if cleaned and cleaned.lower() not in PLACEHOLDER_KEYS:
            return cleaned
    return None


def _is_severe_htn(patient: Tier1PatientInput | Tier2PatientInput) -> bool:
    return patient.sbp_mmhg > SBP_SEVERE_HTN or patient.dbp_mmhg > DBP_SEVERE_HTN


def _assert_zero_pii_keys(obj: Any) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).lower() in FORBIDDEN_PII_KEYS:
                raise ValueError(f"Zero-PII gate violation: forbidden key {k!r} detected")
            _assert_zero_pii_keys(v)
    elif isinstance(obj, list):
        for item in obj:
            _assert_zero_pii_keys(item)


def build_zero_pii_clinical_context(
    patient: Tier1PatientInput | Tier2PatientInput,
    risk_tier: RiskTier,
    baseline_estimates: list[BaselineRiskEstimate],
    ml_fatal_risk: MLFatalRiskEstimate | None,
    what_if_scenarios: list[WhatIfScenario],
    retrieved_chunks: list[GuidelineChunk],
) -> dict[str, Any]:
    """Construct a strict Zero-PII clinical context dictionary (UU PDP Ps. 56)."""
    tier_mode: Literal["tier1", "tier2"] = (
        "tier2" if isinstance(patient, Tier2PatientInput) else "tier1"
    )
    clinical_params: dict[str, Any] = {
        "age_years": patient.age_years,
        "sex": patient.sex,
        "sbp_mmhg": patient.sbp_mmhg,
        "dbp_mmhg": patient.dbp_mmhg,
        "bmi_kg_m2": patient.bmi_kg_m2,
        "smoking_status": patient.smoking_status,
        "diabetes_hx": patient.diabetes_hx,
        "bp_meds": patient.bp_meds,
        "physical_activity": patient.physical_activity,
        "waist_cm": patient.waist_cm,
        "family_hx_early_cvd": patient.family_hx_early_cvd,
        "severe_htn": _is_severe_htn(patient),
    }
    if isinstance(patient, Tier2PatientInput):
        clinical_params.update(
            {
                "total_chol_mg_dl": patient.total_chol_mg_dl,
                "hdl_chol_mg_dl": patient.hdl_chol_mg_dl,
                "statin_use": patient.statin_use,
                "egfr_ckdepi2021": round(patient.egfr_ckdepi2021, 1)
                if patient.egfr_ckdepi2021 is not None
                else None,
                "hba1c_pct": patient.hba1c_pct,
                "uacr_mg_g": patient.uacr_mg_g,
            }
        )

    baseline_summaries = [
        {
            "engine": est.engine,
            "variant": est.variant,
            "region": est.region,
            "horizon_years": est.horizon_years,
            "outcome": est.outcome,
            "risk_pct": est.risk_pct,
            "score_raw": est.score_raw,
            "risk_category": est.risk_category,
        }
        for est in baseline_estimates
        if est.applicable
    ]

    context = {
        "tier_mode": tier_mode,
        "risk_tier": risk_tier,
        "clinical_parameters": clinical_params,
        "deterministic_baselines_total_cvd": baseline_summaries,
        "ml_fatal_cvd_mortality": (
            {
                "outcome_label": ml_fatal_risk.outcome_label,
                "risk_pct": ml_fatal_risk.risk_pct,
                "risk_band": ml_fatal_risk.risk_band,
            }
            if ml_fatal_risk is not None
            else None
        ),
        "top_modifiable_what_if": [
            {
                "label": s.label,
                "engine_used": s.engine_used,
                "abs_reduction": s.abs_reduction_pct,
            }
            for s in what_if_scenarios[:4]
        ],
        "guideline_chunks": [
            {
                "chunk_id": c.chunk_id,
                "guideline_id": c.guideline_id,
                "year": c.year,
                "section": c.section,
                "rec_class": c.rec_class,
                "evidence_level": c.evidence_level,
                "text": c.text,
            }
            for c in retrieved_chunks
        ],
    }
    _assert_zero_pii_keys(context)
    return context


def _check_severe_htn_exercise_safety(text: str) -> str | None:
    for sentence in re.split(r"[.!?\n;]+", text):
        if _VIGOROUS_EXERCISE_RE.search(sentence) and not _NEGATION_RE.search(sentence):
            return f"Unsafe vigorous-exercise recommendation under severe HTN: {sentence.strip()!r}"
    return None


def _validate_advisory_guardrails(
    advisory: ClinicalAdvisoryOutput,
    retrieved_chunks: list[GuidelineChunk],
    severe_htn: bool,
) -> list[str]:
    violations: list[str] = []
    valid_ids = {c.chunk_id for c in retrieved_chunks}

    if not advisory.guideline_recommendations:
        violations.append("At least one cited guideline recommendation is required.")
    for item in advisory.guideline_recommendations:
        if item.citation_id not in valid_ids:
            violations.append(f"Hallucinated or unretrieved citation_id: {item.citation_id!r}")

    combined_text = " ".join(
        [advisory.summary, advisory.follow_up_timeline]
        + [r.recommendation for r in advisory.guideline_recommendations]
    )

    dose_match = _DRUG_DOSE_RE.search(combined_text)
    if dose_match:
        violations.append(f"Prescriptive drug dosing prohibited: {dose_match.group(0)!r}")

    if severe_htn:
        ex_err = _check_severe_htn_exercise_safety(combined_text)
        if ex_err:
            violations.append(ex_err)

    return violations


def _extract_json_text(raw_text: str) -> str:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _follow_up_matrix(risk_tier: RiskTier, tier_mode: Literal["tier1", "tier2"], severe_htn: bool) -> tuple[str, str]:
    if severe_htn:
        return (
            "Evaluasi klinis segera hari ini untuk hipertensi berat (>180/120 mmHg), "
            "eksklusi kerusakan organ target, lalu kontrol ulang sesuai stabilisasi dokter.",
            "Pasien menunjukkan hipertensi berat yang memerlukan evaluasi segera sebelum "
            "mengandalkan rencana preventif rutin.",
        )

    matrix: dict[tuple[RiskTier, Literal["tier1", "tier2"]], tuple[str, str]] = {
        ("low", "tier1"): (
            "Pemantauan ulang skrining Tier 1 setiap 1–2 tahun di Puskesmas/FKTP.",
            "Risiko kardiovaskular primer rendah (skrining lab-free). Fokus pada pemeliharaan gaya hidup sehat.",
        ),
        ("low", "tier2"): (
            "Evaluasi ulang faktor risiko dan profil lipid setiap 4–6 tahun (lebih cepat bila ada perubahan klinis).",
            "Risiko kardiovaskular primer 10 tahun rendah (<5%). Pertahankan pola hidup ramah jantung.",
        ),
        ("borderline", "tier1"): (
            "Kontrol ulang dalam 6–12 bulan dan pertimbangkan pemeriksaan laboratorium Tier 2 bila ada faktor risiko tambahan.",
            "Risiko borderline pada skrining non-lab. Penguatan gaya hidup dan identifikasi faktor penguat risiko dianjurkan.",
        ),
        ("borderline", "tier2"): (
            "Evaluasi ulang dalam 6–12 bulan dengan telaah faktor penguat risiko (riwayat keluarga, CKD, sindrom metabolik).",
            "Risiko 10 tahun borderline (5,0%–7,4%). Diskusikan strategi preventif terarah bersama dokter.",
        ),
        ("intermediate", "tier1"): (
            "Jadwalkan pemeriksaan laboratorium Tier 2 (TC, HDL, HbA1c, kreatinin/eGFR) dalam 1–3 bulan.",
            "Risiko menengah pada skrining non-lab. Eskalasi ke Tier 2 diperlukan untuk mempertajam stratifikasi risiko.",
        ),
        ("intermediate", "tier2"): (
            "Kontrol dokter dalam 1–3 bulan untuk diskusi keputusan bersama terkait pencegahan farmakologis dan target TD/lipid.",
            "Risiko 10 tahun menengah (7,5%–19,9%). Bandingkan estimasi AS (PREVENT) dan regional Indonesia (SCORE2-AP/WHO SEA).",
        ),
        ("high", "tier1"): (
            "Segera lengkapi laboratorium Tier 2 dan konsultasi dokter dalam 2–4 minggu; rujuk Sp.JP bila disertai komorbiditas berat.",
            "Risiko tinggi terdeteksi pada skrining non-lab. Diperlukan evaluasi klinis intensif dan pelengkapan profil lab.",
        ),
        ("high", "tier2"): (
            "Kontrol dokter dalam 2–4 minggu (profil lipid ulang 4–12 minggu pasca-intervensi) dan pertimbangkan rujukan Sp.JP/FKTRL bila diperlukan.",
            "Risiko 10 tahun tinggi (>=20%). Intervensi gaya hidup intensif dan evaluasi terapi preventif komprehensif oleh dokter dianjurkan.",
        ),
    }
    return matrix[(risk_tier, tier_mode)]


def get_deterministic_advisory(
    patient: Tier1PatientInput | Tier2PatientInput,
    risk_tier: RiskTier,
    retrieved_chunks: list[GuidelineChunk],
    *,
    abstention_note: str | None = None,
    prompt_hash: str = "",
) -> ClinicalAdvisoryOutput:
    """Return a strictly cited 4-tier × 2-mode deterministic clinical advisory fallback."""
    tier_mode: Literal["tier1", "tier2"] = (
        "tier2" if isinstance(patient, Tier2PatientInput) else "tier1"
    )
    severe_htn = _is_severe_htn(patient)
    follow_up, summary = _follow_up_matrix(risk_tier, tier_mode, severe_htn)

    recommendations: list[GuidelineRecommendationItem] = []
    for chunk in retrieved_chunks[:4]:
        recommendations.append(
            GuidelineRecommendationItem(
                citation_id=chunk.chunk_id,
                title=f"{chunk.guideline_id} ({chunk.year}) — {chunk.section}",
                recommendation=chunk.text,
                rec_class=chunk.rec_class,
                evidence_level=chunk.evidence_level,
            )
        )

    if not recommendations:
        recommendations.append(
            GuidelineRecommendationItem(
                citation_id="DETERMINISTIC_FALLBACK_LOCAL",
                title="Protokol Pencegahan Primer Standar",
                recommendation=(
                    "Jaga berat badan ideal, lakukan aktivitas fisik aerobik sedang minimal 150 menit/minggu "
                    "(bila tidak ada hipertensi berat atau kontraindikasi), berhenti merokok, serta pantau "
                    "tekanan darah secara berkala sesuai arahan dokter."
                ),
                rec_class="I",
                evidence_level="B",
            )
        )

    contraindications: list[str] = []
    if severe_htn:
        contraindications.append("SEVERE_HTN_EXERCISE_CONTRAINDICATION")
        summary += " Hindari olahraga berat atau intensitas tinggi sampai tekanan darah terkendali."

    red_flags = [
        f"Segera ke IGD ({PNPK_SKA_CITATION}) jika muncul nyeri dada akut menekan >15 menit, "
        "sesak napas saat istirahat, keringat dingin, atau sinkop.",
        "Segera cari pertolongan medis jika timbul kelemahan satu sisi tubuh, bicara pelo, atau gangguan penglihatan mendadak.",
    ]

    return ClinicalAdvisoryOutput(
        source="deterministic_fallback",
        model_name="deterministic_rules_v2",
        citations_verified=bool(retrieved_chunks),
        risk_tier=risk_tier,
        tier_mode=tier_mode,
        summary=summary,
        guideline_recommendations=recommendations,
        follow_up_timeline=follow_up,
        red_flag_reminders=red_flags,
        contraindication_flags=contraindications,
        abstention_note=abstention_note,
        disclaimer=ADVISORY_DISCLAIMER,
        retrieved_chunk_ids=[c.chunk_id for c in retrieved_chunks],
        prompt_hash=prompt_hash,
    )


def _build_llm_prompt(context: dict[str, Any]) -> str:
    return (
        "Anda adalah asisten CDSS kardiologi preventif untuk TENAGA KESEHATAN (HCP-facing) di Indonesia.\n"
        "Gunakan HANYA fakta dari JSON berikut (Zero-PII) dan JANGAN menghitung ulang angka risiko.\n"
        "Aturan ketat:\n"
        "1. Jawab HANYA dalam format JSON valid tanpa markdown fence.\n"
        "2. Setiap item di guideline_recommendations WAJIB memakai citation_id persis dari guideline_chunks.\n"
        "3. DILARANG meresepkan dosis obat spesifik (contoh terlarang: 'atorvastatin 40 mg').\n"
        "4. Jika clinical_parameters.severe_htn == true, WAJIB sertakan 'SEVERE_HTN_EXERCISE_CONTRAINDICATION' "
        "pada contraindication_flags dan JANGAN menyarankan olahraga intensitas tinggi/berat/HIIT.\n"
        "5. Gunakan bahasa Indonesia klinis yang ringkas dan profesional.\n\n"
        "Skema JSON output:\n"
        "{\n"
        '  "summary": "string",\n'
        '  "guideline_recommendations": [\n'
        '    {"citation_id": "...", "title": "...", "recommendation": "...", "rec_class": "I", "evidence_level": "A"}\n'
        "  ],\n"
        '  "follow_up_timeline": "string",\n'
        '  "red_flag_reminders": ["string"],\n'
        '  "contraindication_flags": ["string"],\n'
        '  "abstention_note": null\n'
        "}\n\n"
        f"Konteks Klinis (Zero-PII):\n{json.dumps(context, ensure_ascii=False)}"
    )


def generate_clinical_advisory(
    patient: Tier1PatientInput | Tier2PatientInput,
    risk_tier: RiskTier,
    baseline_estimates: list[BaselineRiskEstimate],
    ml_fatal_risk: MLFatalRiskEstimate | None,
    what_if_scenarios: list[WhatIfScenario],
    retrieved_chunks: list[GuidelineChunk],
    *,
    api_key: str | None = None,
    model_name: str | None = None,
    allow_live_llm: bool | None = None,
    timeout_s: float = 10.0,
    max_retries: int = 1,
    retry_delay_s: float = 0.3,
) -> ClinicalAdvisoryOutput:
    """Call Gemini 3.8 Flash with header auth, guardrails, and guaranteed return/fallback."""
    tier_mode: Literal["tier1", "tier2"] = (
        "tier2" if isinstance(patient, Tier2PatientInput) else "tier1"
    )
    severe_htn = _is_severe_htn(patient)

    context = build_zero_pii_clinical_context(
        patient=patient,
        risk_tier=risk_tier,
        baseline_estimates=baseline_estimates,
        ml_fatal_risk=ml_fatal_risk,
        what_if_scenarios=what_if_scenarios,
        retrieved_chunks=retrieved_chunks,
    )
    prompt = _build_llm_prompt(context)
    prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]

    if allow_live_llm is None:
        allow_live_llm = os.getenv("CDSS_ALLOW_LIVE_LLM", "true").lower() not in {"0", "false", "no"}

    resolved_key = resolve_gemini_api_key(api_key)
    if not allow_live_llm or not resolved_key:
        reason = "Live LLM dinonaktifkan oleh konfigurasi." if not allow_live_llm else "GEMINI_API_KEY belum dikonfigurasi."
        return get_deterministic_advisory(
            patient=patient,
            risk_tier=risk_tier,
            retrieved_chunks=retrieved_chunks,
            abstention_note=reason,
            prompt_hash=prompt_hash,
        )

    target_model = model_name or os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
    url = f"{GEMINI_API_BASE}/{target_model}:generateContent"
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": resolved_key,
    }
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "responseMimeType": "application/json",
            "temperature": 0.1,
        },
    }

    last_reason = "Koneksi Gemini tidak tersedia."
    for attempt in range(max_retries + 1):
        try:
            response = httpx.post(url, headers=headers, json=payload, timeout=timeout_s)
            if response.status_code == 200:
                data = response.json()
                candidates = data.get("candidates", [])
                if not candidates or "content" not in candidates[0] or "parts" not in candidates[0]["content"]:
                    last_reason = "Respons Gemini kosong atau struktur candidates tidak valid."
                    break
                raw_text = candidates[0]["content"]["parts"][0].get("text", "")
                parsed = json.loads(_extract_json_text(raw_text))
                if not isinstance(parsed, dict):
                    last_reason = "Output JSON Gemini bukan objek."
                    break

                flags = list(parsed.get("contraindication_flags") or [])
                if severe_htn and "SEVERE_HTN_EXERCISE_CONTRAINDICATION" not in flags:
                    flags.append("SEVERE_HTN_EXERCISE_CONTRAINDICATION")

                advisory = ClinicalAdvisoryOutput(
                    source="gemini",
                    model_name=target_model,
                    citations_verified=True,
                    risk_tier=risk_tier,
                    tier_mode=tier_mode,
                    summary=parsed["summary"],
                    guideline_recommendations=[
                        GuidelineRecommendationItem(**item)
                        for item in parsed.get("guideline_recommendations", [])
                    ],
                    follow_up_timeline=parsed["follow_up_timeline"],
                    red_flag_reminders=list(parsed.get("red_flag_reminders") or []),
                    contraindication_flags=flags,
                    abstention_note=parsed.get("abstention_note"),
                    disclaimer=ADVISORY_DISCLAIMER,
                    retrieved_chunk_ids=[c.chunk_id for c in retrieved_chunks],
                    prompt_hash=prompt_hash,
                )
                violations = _validate_advisory_guardrails(advisory, retrieved_chunks, severe_htn)
                if violations:
                    logger.warning("Gemini advisory rejected by guardrails: %s", violations)
                    return get_deterministic_advisory(
                        patient=patient,
                        risk_tier=risk_tier,
                        retrieved_chunks=retrieved_chunks,
                        abstention_note="Output AI ditolak oleh guardrail klinis: " + "; ".join(violations),
                        prompt_hash=prompt_hash,
                    )
                # Explicit return closing v1 missing-return bug permanently
                return advisory

            if response.status_code in {429, 503}:
                last_reason = f"Gemini HTTP {response.status_code} (antrean/rate limit)."
                if attempt < max_retries:
                    if retry_delay_s > 0:
                        time.sleep(retry_delay_s)
                    continue
            else:
                last_reason = f"Gemini HTTP {response.status_code}."
                break
        except httpx.TimeoutException:
            last_reason = "Permintaan ke Gemini timeout."
            if attempt < max_retries:
                if retry_delay_s > 0:
                    time.sleep(retry_delay_s)
                continue
        except (ValueError, KeyError, TypeError, httpx.HTTPError) as exc:
            logger.warning("Error parsing or calling Gemini: %s", exc)
            last_reason = f"Kegagalan validasi/jaringan Gemini: {type(exc).__name__}."
            break

    return get_deterministic_advisory(
        patient=patient,
        risk_tier=risk_tier,
        retrieved_chunks=retrieved_chunks,
        abstention_note=last_reason,
        prompt_hash=prompt_hash,
    )

