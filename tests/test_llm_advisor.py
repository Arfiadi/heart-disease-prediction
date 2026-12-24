"""Offline mocked unit tests for Hybrid RAG, Gemini 3.8 Flash advisor, guardrails, and Zero-PII."""

from __future__ import annotations

import json
import time

import httpx
import pytest

from src.baselines import run_baseline_suite, simulate_modifiable_interventions
from src.core import Tier1PatientInput, Tier2PatientInput
from src.rag import GuidelineHybridRetriever
from src.services.llm_advisor import (
    FORBIDDEN_PII_KEYS,
    build_zero_pii_clinical_context,
    generate_clinical_advisory,
    get_deterministic_advisory,
)


def _sample_tier2(**overrides) -> Tier2PatientInput:
    payload = {
        "age_years": 54,
        "sex": "male",
        "sbp_mmhg": 148.0,
        "dbp_mmhg": 92.0,
        "bmi_kg_m2": 28.0,
        "smoking_status": "current",
        "diabetes_hx": True,
        "bp_meds": False,
        "physical_activity": "low",
        "total_chol_mg_dl": 235.0,
        "hdl_chol_mg_dl": 40.0,
        "statin_use": False,
        "egfr_ckdepi2021": 72.0,
        "hba1c_pct": 8.1,
    }
    payload.update(overrides)
    return Tier2PatientInput(**payload)


def _sample_tier1(**overrides) -> Tier1PatientInput:
    payload = {
        "age_years": 48,
        "sex": "female",
        "sbp_mmhg": 124.0,
        "dbp_mmhg": 78.0,
        "bmi_kg_m2": 23.5,
        "smoking_status": "never",
        "diabetes_hx": False,
        "bp_meds": False,
        "physical_activity": "moderate",
    }
    payload.update(overrides)
    return Tier1PatientInput(**payload)


class _FakeResponse:
    def __init__(self, status_code: int, payload: dict) -> None:
        self.status_code = status_code
        self._payload = payload

    def json(self) -> dict:
        return self._payload


def _gemini_json_response(
    citation_id: str,
    *,
    summary: str = "Ringkasan preventif pasien risiko menengah.",
    recommendation: str = "Fokus pada berhenti merokok, pola makan DASH, dan kontrol TD berkala.",
    flags: list[str] | None = None,
) -> dict:
    body = {
        "summary": summary,
        "guideline_recommendations": [
            {
                "citation_id": citation_id,
                "title": "Pedoman Pencegahan",
                "recommendation": recommendation,
                "rec_class": "I",
                "evidence_level": "A",
            }
        ],
        "follow_up_timeline": "Kontrol dokter dalam 1–3 bulan.",
        "red_flag_reminders": ["Segera ke IGD jika nyeri dada akut >15 menit."],
        "contraindication_flags": flags or [],
        "abstention_note": None,
    }
    return {"candidates": [{"content": {"parts": [{"text": json.dumps(body)}]}}]}


def test_hybrid_rag_retrieves_severe_htn_chunk() -> None:
    retriever = GuidelineHybridRetriever()
    chunks = retriever.retrieve(
        "hipertensi berat olahraga tekanan darah",
        risk_tier="high",
        mode="tier2",
        clinical_tags=["severe_htn", "hypertension"],
        top_k=4,
    )
    assert len(chunks) == 4
    assert any("severe_htn" in c.tags for c in chunks)
    assert all(c.mode in {"tier2", "both"} for c in chunks)


def test_gemini_http_200_returns_and_uses_header_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    patient = _sample_tier2()
    retriever = GuidelineHybridRetriever()
    chunks = retriever.retrieve("diabetes merokok lipid", risk_tier="intermediate", mode="tier2", top_k=4)
    baselines = run_baseline_suite(patient)
    what_ifs = simulate_modifiable_interventions(patient)
    captured: dict = {}

    def fake_post(url: str, headers: dict, json: dict, timeout: float):
        captured["url"] = url
        captured["headers"] = headers
        captured["payload"] = json
        captured["timeout"] = timeout
        return _FakeResponse(200, _gemini_json_response(chunks[0].chunk_id))

    monkeypatch.setattr(httpx, "post", fake_post)

    out = generate_clinical_advisory(
        patient=patient,
        risk_tier="intermediate",
        baseline_estimates=baselines,
        ml_fatal_risk=None,
        what_if_scenarios=what_ifs,
        retrieved_chunks=chunks,
        api_key="test-secret-key-12345",
        model_name="gemini-3.8-flash",
        allow_live_llm=True,
    )
    assert out.source == "gemini"
    assert out.model_name == "gemini-3.8-flash"
    assert out.citations_verified is True
    assert "?key=" not in captured["url"]
    assert captured["headers"]["x-goog-api-key"] == "test-secret-key-12345"
    assert out.guideline_recommendations[0].citation_id == chunks[0].chunk_id


def test_hallucinated_citation_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    patient = _sample_tier2()
    chunks = GuidelineHybridRetriever().retrieve("lipid", risk_tier="intermediate", mode="tier2", top_k=3)

    monkeypatch.setattr(
        httpx,
        "post",
        lambda *a, **kw: _FakeResponse(200, _gemini_json_response("FAKE_HALLUCINATED_ID_999")),
    )
    out = generate_clinical_advisory(
        patient, "intermediate", [], None, [], chunks, api_key="valid-key", allow_live_llm=True
    )
    assert out.source == "deterministic_fallback"
    assert out.abstention_note is not None
    assert "citation_id" in out.abstention_note


def test_malformed_json_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    patient = _sample_tier1()
    chunks = GuidelineHybridRetriever().retrieve("preventif", risk_tier="low", mode="tier1", top_k=3)

    bad_payload = {"candidates": [{"content": {"parts": [{"text": "{not-valid-json"}]}}]}
    monkeypatch.setattr(httpx, "post", lambda *a, **kw: _FakeResponse(200, bad_payload))
    out = generate_clinical_advisory(
        patient, "low", [], None, [], chunks, api_key="valid-key", allow_live_llm=True
    )
    assert out.source == "deterministic_fallback"


@pytest.mark.parametrize("error_mode", ["429", "503", "timeout"])
def test_transient_failures_degrade_fast(monkeypatch: pytest.MonkeyPatch, error_mode: str) -> None:
    patient = _sample_tier1()
    chunks = GuidelineHybridRetriever().retrieve("preventif", risk_tier="low", mode="tier1", top_k=3)

    def fake_post(*args, **kwargs):
        if error_mode == "timeout":
            raise httpx.TimeoutException("timed out")
        return _FakeResponse(int(error_mode), {})

    monkeypatch.setattr(httpx, "post", fake_post)
    t0 = time.monotonic()
    out = generate_clinical_advisory(
        patient,
        "low",
        [],
        None,
        [],
        chunks,
        api_key="valid-key",
        allow_live_llm=True,
        max_retries=1,
        retry_delay_s=0.0,
    )
    assert time.monotonic() - t0 < 1.0
    assert out.source == "deterministic_fallback"


def test_severe_htn_blocks_vigorous_exercise_and_flags_contraindication(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patient = _sample_tier2(sbp_mmhg=192.0, dbp_mmhg=104.0)
    chunks = GuidelineHybridRetriever().retrieve(
        "hipertensi berat", risk_tier="high", mode="tier2", clinical_tags=["severe_htn"], top_k=4
    )
    monkeypatch.setattr(
        httpx,
        "post",
        lambda *a, **kw: _FakeResponse(
            200,
            _gemini_json_response(
                chunks[0].chunk_id,
                recommendation="Mulai olahraga intensitas tinggi dan HIIT 4 kali seminggu.",
            ),
        ),
    )
    out = generate_clinical_advisory(
        patient, "high", [], None, [], chunks, api_key="valid-key", allow_live_llm=True
    )
    assert out.source == "deterministic_fallback"
    assert "SEVERE_HTN_EXERCISE_CONTRAINDICATION" in out.contraindication_flags


def test_prescriptive_drug_dosing_blocked(monkeypatch: pytest.MonkeyPatch) -> None:
    patient = _sample_tier2()
    chunks = GuidelineHybridRetriever().retrieve("lipid", risk_tier="high", mode="tier2", top_k=3)
    monkeypatch.setattr(
        httpx,
        "post",
        lambda *a, **kw: _FakeResponse(
            200,
            _gemini_json_response(
                chunks[0].chunk_id,
                recommendation="Berikan resep atorvastatin 40 mg sekali sehari malam.",
            ),
        ),
    )
    out = generate_clinical_advisory(
        patient, "high", [], None, [], chunks, api_key="valid-key", allow_live_llm=True
    )
    assert out.source == "deterministic_fallback"
    assert out.abstention_note is not None
    assert "dosing" in out.abstention_note.lower()


def test_zero_pii_context_contains_no_pii_keys() -> None:
    patient = _sample_tier2()
    chunks = GuidelineHybridRetriever().retrieve("lipid", risk_tier="intermediate", mode="tier2", top_k=3)
    ctx = build_zero_pii_clinical_context(patient, "intermediate", [], None, [], chunks)

    def _collect_keys(obj) -> set[str]:
        keys: set[str] = set()
        if isinstance(obj, dict):
            for k, v in obj.items():
                keys.add(str(k).lower())
                keys |= _collect_keys(v)
        elif isinstance(obj, list):
            for item in obj:
                keys |= _collect_keys(item)
        return keys

    assert not (_collect_keys(ctx) & FORBIDDEN_PII_KEYS)


@pytest.mark.parametrize("risk_tier", ["low", "borderline", "intermediate", "high"])
@pytest.mark.parametrize("is_tier2", [False, True])
def test_deterministic_fallback_matrix_and_typo_fix(risk_tier: str, is_tier2: bool) -> None:
    patient = _sample_tier2() if is_tier2 else _sample_tier1()
    mode = "tier2" if is_tier2 else "tier1"
    chunks = GuidelineHybridRetriever().retrieve("preventif", risk_tier=risk_tier, mode=mode, top_k=3)
    out = get_deterministic_advisory(patient, risk_tier, chunks)  # type: ignore[arg-type]
    assert out.source == "deterministic_fallback"
    assert out.risk_tier == risk_tier
    assert out.tier_mode == mode
    assert out.citations_verified is True
    assert "berat bandan" not in out.model_dump_json().lower()
