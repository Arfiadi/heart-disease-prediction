"""Streamlit Clinician Cockpit v2.0 — Primary Care Cardiovascular Risk Stratification CDSS."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import shap
import streamlit as st
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.core import (  # noqa: E402
    LOINC_CODES,
    SECONDARY_PREVENTION_ICD10_PREFIXES,
    AcuteSymptomFlags,
    AssessmentResult,
    EligibilityContext,
    Tier1PatientInput,
    Tier2PatientInput,
)
from src.data.reference_loaders import load_ski_2023_reference  # noqa: E402
from src.services.audit_logger import AuditLogger  # noqa: E402
from src.services.fhir_mapper import from_fhir_bundle  # noqa: E402
from src.services.orchestrator import (  # noqa: E402
    CDSSRuntimeResources,
    _patient_to_ml_dataframe,
    assess_patient,
    get_runtime_resources,
)
from src.ui import (  # noqa: E402
    apply_custom_styles,
    build_fairness_dataframe,
    compute_shap_fatal_cvd,
    generate_clinical_report_v2,
    generate_fhir_report_json,
    plot_calibration_loess,
    plot_decision_curve,
    plot_regional_comparison,
    plot_risk_gauge_v2,
    plot_shap_fatal_cvd,
    plot_what_if_bars,
    render_system_banner,
)

st.set_page_config(
    page_title="Primary Care CVD CDSS v2.0",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)
apply_custom_styles()


@st.cache_resource
def load_resources() -> CDSSRuntimeResources:
    return get_runtime_resources()


@st.cache_resource
def load_shap_explainer(_pipeline: Any) -> Any:
    classifier = _pipeline.named_steps["classifier"]
    return shap.TreeExplainer(classifier)


RESOURCES = load_resources()
MODEL_CARD = RESOURCES.model_card
DATASET_CARD = RESOURCES.dataset_card

PRESETS: dict[str, dict[str, Any]] = {
    "Custom Input": {},
    "1. Dewasa Sehat Tier 1 (<5%)": {
        "mode": "Tier 1 (Lab-Free)",
        "age_years": 38,
        "sex": "female",
        "sbp_mmhg": 116.0,
        "dbp_mmhg": 74.0,
        "bmi_kg_m2": 22.0,
        "waist_cm": 74.0,
        "smoking_status": "never",
        "diabetes_hx": False,
        "bp_meds": False,
        "physical_activity": "high",
        "acute_chest_pain_gt_15m": False,
    },
    "2. DM + Hipertensi Tier 2 (HbA1c 9,2% — Erratum Okt 2026)": {
        "mode": "Tier 2 (Lab-Enhanced)",
        "age_years": 50,
        "sex": "female",
        "sbp_mmhg": 160.0,
        "dbp_mmhg": 90.0,
        "bmi_kg_m2": 35.0,
        "waist_cm": 100.0,
        "smoking_status": "never",
        "diabetes_hx": True,
        "bp_meds": True,
        "physical_activity": "low",
        "total_chol_mg_dl": 200.0,
        "hdl_chol_mg_dl": 45.0,
        "statin_use": False,
        "egfr_ckdepi2021": 90.0,
        "hba1c_pct": 9.2,
        "uacr_mg_g": 0.0,
        "acute_chest_pain_gt_15m": False,
    },
    "3. Hipertensi Berat Tier 2 (SBP 190 mmHg)": {
        "mode": "Tier 2 (Lab-Enhanced)",
        "age_years": 58,
        "sex": "male",
        "sbp_mmhg": 190.0,
        "dbp_mmhg": 108.0,
        "bmi_kg_m2": 29.0,
        "waist_cm": 102.0,
        "smoking_status": "current",
        "diabetes_hx": True,
        "bp_meds": True,
        "physical_activity": "sedentary",
        "total_chol_mg_dl": 248.0,
        "hdl_chol_mg_dl": 38.0,
        "statin_use": False,
        "egfr_ckdepi2021": 62.0,
        "hba1c_pct": 8.4,
        "uacr_mg_g": 45.0,
        "acute_chest_pain_gt_15m": False,
    },
    "4. Simulasi Red-Flag SKA Akut (Bypass IGD)": {
        "mode": "Tier 1 (Lab-Free)",
        "age_years": 56,
        "sex": "male",
        "sbp_mmhg": 152.0,
        "dbp_mmhg": 94.0,
        "bmi_kg_m2": 27.5,
        "waist_cm": 96.0,
        "smoking_status": "current",
        "diabetes_hx": False,
        "bp_meds": False,
        "physical_activity": "sedentary",
        "acute_chest_pain_gt_15m": True,
    },
}


def _primary_total_cvd_pct(result: AssessmentResult) -> tuple[str, float] | None:
    for engine_pref in ("AHA-PREVENT", "WHO-2019-SEA", "SCORE2-AP"):
        match = next(
            (
                e
                for e in result.baseline_estimates
                if e.engine == engine_pref
                and e.applicable
                and e.horizon_years == 10
                and e.outcome == "total_cvd"
                and e.risk_pct is not None
            ),
            None,
        )
        if match is not None and match.risk_pct is not None:
            return f"{match.engine} ({match.variant})", match.risk_pct
    return None


def page_home() -> None:
    render_system_banner(MODEL_CARD)
    st.title("🫀 Primary Care Cardiovascular Risk Stratification CDSS v2.0")
    st.markdown(
        "Alat bantu keputusan klinis (**HCP-facing**) untuk **pencegahan primer kardiovaskular** "
        "pada dewasa asimtomatik usia **30–79 tahun** tanpa riwayat CVD di layanan primer Indonesia "
        "(FKTP / Puskesmas / CKG / MCU)."
    )
    st.warning(
        "**Disclaimer Klinis & Batas Penggunaan:** Sistem ini ditujukan khusus bagi tenaga kesehatan "
        "dan keperluan riset/edukasi. **Bukan** diagnosis otomatis, **bukan** pengganti keputusan dokter, "
        "dan **tidak berlaku** pada nyeri dada akut (SKA), pencegahan sekunder, atau kehamilan."
    )

    t1 = MODEL_CARD.get("tiers", {}).get("tier1", {})
    t2 = MODEL_CARD.get("tiers", {}).get("tier2", {})
    n_clean = DATASET_CARD.get("events_1999_2018", {}).get("n_clean_pp", 0)
    t1_auc = t1.get("temporal_holdout_2007_2010", {}).get("discrimination", {}).get("auroc")
    t2_auc = t2.get("temporal_holdout_2007_2010", {}).get("discrimination", {}).get("auroc")
    asian_c = t2.get("nh_asian_2011_2018_evaluation", {}).get("survival_c_index")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Kohort NHANES CleanPP", f"{n_clean:,}" if n_clean else "N/A", "1999–2018 + LMF 2019")
    c2.metric("Tier 1 AUROC (2007–2010)", f"{t1_auc:.4f}" if isinstance(t1_auc, (int, float)) else "N/A", "Lab-Free Fatal CVD")
    c3.metric("Tier 2 AUROC (2007–2010)", f"{t2_auc:.4f}" if isinstance(t2_auc, (int, float)) else "N/A", "Lab-Enhanced Fatal CVD")
    c4.metric("NH-Asian C-index (2011–18)", f"{asian_c:.4f}" if isinstance(asian_c, (int, float)) else "N/A", "Sub-grup Asia (N=2.061)")

    st.divider()
    col_l, col_r = st.columns([1.3, 1])
    with col_l:
        st.subheader("Pemisahan Semantik Tiga Lapis (Anti-Bias)")
        st.markdown(
            """
            1. **Layer 0 — Safety & Eligibility Gate:** *Hard bypass* instan untuk *red-flag* SKA (`Kepmenkes HK.01.07/MENKES/876/2026`), eksklusi pencegahan sekunder WHO ICD-10 (2010), dan peringatan krisis `SBP > 180` / `DBP > 120` tanpa *silent clipping*.
            2. **Layer 1A — Total CVD 10-Th (Fatal + Non-Fatal):** Persamaan klinis deterministik tervalidasi — **AHA PREVENT (Oct 2026 Erratum)**, **ESC SCORE2 Asia-Pacific (*Very High-Risk* Indonesia)**, **WHO 2019 Southeast Asia**, dan **JAKVAS (Kusmana 2002)**.
            3. **Layer 1B — 10-Yr Fatal CVD Mortality (ML Terbuka):** Model *competing-risk* monotonik (`skops`) pada NHANES 1999–2018 + NCHS 2019 LMF — **dilabeli jujur sebagai mortalitas fatal saja (BUKAN Total CVD)**.
            4. **Layer 3 — Hybrid RAG + Gemini 3.8 Flash:** Terikat pada 20 *chunk* pedoman terverifikasi dengan *Zero-PII gate* (UU PDP Ps. 56) & fallback deterministik 4 jenjang × 2 mode.
            """
        )
        tier_df = pd.DataFrame(
            [
                {
                    "Mode": "Tier 1 (Lab-Free)",
                    "Konteks": "Puskesmas / Posbindu / CKG",
                    "Input Utama": "Usia, sex, TD, IMT, waist, rokok, DM, obat HTN, aktivitas fisik",
                    "Baseline Aktif": "JAKVAS (30–64) + WHO 2019 Non-Lab SEA (40–74)",
                },
                {
                    "Mode": "Tier 2 (Lab-Enhanced)",
                    "Konteks": "Klinik Pratama / MCU",
                    "Input Utama": "Tier 1 + TC, HDL, eGFR (CKD-EPI 2021) / Kreatinin, statin, ops. HbA1c/UACR",
                    "Baseline Aktif": "AHA PREVENT (30–79) + SCORE2-AP ID (40–69 non-DM) + WHO 2019 Lab (40–74)",
                },
            ]
        )
        st.dataframe(tier_df, use_container_width=True, hide_index=True)

    with col_r:
        img_path = Path(BASE_DIR) / "assets" / "heart.jpg"
        if img_path.exists():
            st.image(Image.open(img_path), caption="CDSS Pencegahan Primer Kardiovaskular (T₀)", use_container_width=True)


def _render_assessment_panels(patient: Tier1PatientInput | Tier2PatientInput, result: AssessmentResult) -> None:
    gate = result.gate_decision
    if gate.status == "bypass_acute_ska":
        st.markdown(
            f"""
            <div class="emergency-banner">
                <h3>🚨 BYPASS KEGAWATDARURATAN — SUSPEK SKA AKUT</h3>
                <p><strong>{gate.reason}</strong></p>
                <p>{gate.escalation_action or ''}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.download_button(
            "Unduh Ringkasan Eskalasi (.txt)",
            data=generate_clinical_report_v2(patient, result),
            file_name=f"cdss_ska_bypass_{result.assessment_id[:8]}.txt",
            mime="text/plain",
        )
        return

    if not gate.eligible:
        st.error(f"**Di Luar Cakupan ({gate.status}):** {gate.reason}")
        if gate.routing_note:
            st.info(f"**Jalur Rekomendasi:** {gate.routing_note}")
        return

    # Critical warnings & OOD alerts (no silent clipping)
    for w in gate.warnings:
        if w.code == "SEVERE_HTN_ALERT":
            st.markdown(
                f"""
                <div class="severe-htn-banner">
                    <strong>⚠️ PERINGATAN HIPERTENSI BERAT ({w.code})</strong><br/>
                    {w.message}
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.warning(f"[{w.code}] {w.message}")

    if result.ood_warnings:
        with st.expander(f"Catatan Rentang Kalibrasi & OOD ({len(result.ood_warnings)} item — tanpa silent clipping)", expanded=False):
            for w in result.ood_warnings:
                st.write(f"- **[{w.severity.upper()}] `{w.code}`**: {w.message}")

    # Panel A: Deterministic Total CVD Baselines
    st.subheader("A. Total CVD 10 Tahun (Fatal + Non-Fatal — Persamaan Deterministik)")
    primary_total = _primary_total_cvd_pct(result)
    col_g, col_r = st.columns([1, 1.3])
    with col_g:
        if primary_total:
            st.plotly_chart(
                plot_risk_gauge_v2(primary_total[1], title=f"Utama: {primary_total[0]} (%)"),
                use_container_width=True,
            )
        else:
            jakvas = next((e for e in result.baseline_estimates if e.engine == "JAKVAS" and e.applicable), None)
            if jakvas and jakvas.score_raw is not None:
                st.metric("Skor JAKVAS (MONICA Jakarta)", f"{jakvas.score_raw:.0f} poin", f"Kategori: {jakvas.risk_category}")
            else:
                st.info("Tidak ada persamaan persentase aktif pada rentang usia ini; pertimbangkan uji lab Tier 2.")
    with col_r:
        fig_reg = plot_regional_comparison(result.baseline_estimates)
        if fig_reg.data and len(fig_reg.data[0].x) > 0:
            st.plotly_chart(fig_reg, use_container_width=True)
        else:
            st.info("Grafik rentang regional tersedia untuk usia 40–74 tahun.")

    bl_rows = [
        {
            "Engine": e.engine,
            "Varian": e.variant,
            "Region": e.region,
            "Horizon (th)": e.horizon_years,
            "Outcome": e.outcome,
            "Estimasi": f"{e.risk_pct:.2f}%" if e.risk_pct is not None else (f"Skor {e.score_raw:.0f}" if e.score_raw is not None else "N/A"),
            "Kategori": e.risk_category or "-",
            "Aktif": "Ya" if e.applicable else "Tidak",
            "Kalibrasi": "Di rentang" if e.in_calibration_range else "Ekstrapolasi / OOS",
        }
        for e in result.baseline_estimates
    ]
    st.dataframe(pd.DataFrame(bl_rows), use_container_width=True, hide_index=True)

    # Panel B: NHANES Fatal CVD ML + Probability-Space SHAP
    st.divider()
    st.subheader("B. 10-Year Fatal CVD Mortality Risk (NHANES ML — BUKAN Total CVD)")
    if result.ml_fatal_risk is not None:
        ml = result.ml_fatal_risk
        c_m1, c_m2 = st.columns([1, 1.5])
        with c_m1:
            st.metric(
                label=ml.outcome_label,
                value=f"{ml.risk_pct:.2f}%",
                delta=f"Band: {ml.risk_band} • {ml.model_name}",
            )
            st.caption(ml.calibration_note)
        with c_m2:
            pipe = RESOURCES.tier_models.get(result.tier)
            tier_meta = MODEL_CARD.get("tiers", {}).get(result.tier, {})
            if pipe is not None and tier_meta:
                try:
                    feat_cols = list(tier_meta["feature_columns"])
                    x_df = _patient_to_ml_dataframe(patient, feat_cols)
                    explainer = load_shap_explainer(pipe)
                    base_rate = (
                        DATASET_CARD.get("uncensored_1999_2008_subcohort", {}).get("fatal_cvd_10yr_rate_pct", 2.37) / 100.0
                    )
                    shap_map = compute_shap_fatal_cvd(
                        pipe, explainer, x_df, feat_cols, ml.risk_pct / 100.0, base_rate=base_rate
                    )
                    st.plotly_chart(plot_shap_fatal_cvd(shap_map), use_container_width=True)
                except Exception as exc:
                    st.caption(f"Atribusi SHAP tidak tersedia pada runtime ini ({type(exc).__name__}).")
    else:
        st.info("Model ML Fatal CVD belum dimuat.")

    # Panel C: What-If Simulator
    st.divider()
    st.subheader("C. Simulator Intervensi Termodifikasi (What-If Deterministik)")
    if result.what_if_scenarios:
        st.plotly_chart(plot_what_if_bars(result.what_if_scenarios), use_container_width=True)
        wi_df = pd.DataFrame(
            [
                {
                    "Intervensi": s.label,
                    "Engine": s.engine_used,
                    "Baseline": s.baseline_risk_pct,
                    "Proyeksi": s.projected_risk_pct,
                    "Penurunan Absolut": s.abs_reduction_pct,
                    "Penurunan Relatif (%)": s.rel_reduction_pct,
                }
                for s in result.what_if_scenarios
            ]
        )
        st.dataframe(wi_df, use_container_width=True, hide_index=True)
    else:
        st.info("Tidak ada faktor modifikasi utama yang berada di atas target optimal.")

    # Panel D: Cited Clinical Advisory
    st.divider()
    st.subheader("D. Rekomendasi Pedoman Bersitasi (Hybrid RAG + Gemini 3.8 Flash / Fallback)")
    adv = result.advisory or {}
    if adv:
        src_badge = "badge-success" if adv.get("source") == "gemini" else "badge-info"
        st.markdown(
            f'<span class="badge-pill {src_badge}">Sumber: {adv.get("source")} ({adv.get("model_name")})</span> '
            f'<span class="badge-pill badge-warning">Sitasi Terverifikasi: {adv.get("citations_verified")}</span>',
            unsafe_allow_html=True,
        )
        st.markdown(f"**Ringkasan:** {adv.get('summary', '')}")
        st.markdown(f"**Jadwal Tindak Lanjut:** {adv.get('follow_up_timeline', '')}")
        if adv.get("abstention_note"):
            st.caption(f"Catatan Sistem: {adv['abstention_note']}")
        if adv.get("contraindication_flags"):
            st.error("**Kontraindikasi Aktif:** " + ", ".join(adv["contraindication_flags"]))

        for rec in adv.get("guideline_recommendations", []):
            st.markdown(
                f"""
                <div class="action-callout">
                    <strong>[{rec['citation_id']}] {rec['title']}</strong>
                    <em>(Class {rec['rec_class']} • LOE {rec['evidence_level']})</em><br/>
                    {rec['recommendation']}
                </div>
                """,
                unsafe_allow_html=True,
            )

        if adv.get("red_flag_reminders"):
            with st.expander("Pengingat Tanda Bahaya untuk Edukasi Pasien", expanded=False):
                for rf in adv["red_flag_reminders"]:
                    st.write(f"- {rf}")

    # Panel E: HITL Confirmation / Override & Exports
    st.divider()
    st.subheader("E. Konfirmasi Klinisi (HITL) & Ekspor Laporan")
    exp_col1, exp_col2 = st.columns(2)
    with exp_col1:
        st.download_button(
            "📄 Unduh Ringkasan Klinis (.txt Bersih)",
            data=generate_clinical_report_v2(patient, result),
            file_name=f"cdss_v2_report_{result.assessment_id[:8]}.txt",
            mime="text/plain",
            use_container_width=True,
        )
    with exp_col2:
        st.download_button(
            "🔗 Unduh SATUSEHAT FHIR R4 RiskAssessment (.json)",
            data=generate_fhir_report_json(result),
            file_name=f"satusehat_risk_assessment_{result.assessment_id[:8]}.json",
            mime="application/json",
            use_container_width=True,
        )

    with st.form(key=f"hitl_form_{result.assessment_id}"):
        clinician_id = st.text_input("ID Klinisi (akan dipseudonimisasi SHA-256 sebelum disimpan)", value="DR-FKTP-001")
        decision = st.radio("Keputusan Dokter:", ["confirmed", "overridden"], horizontal=True)
        override_reason = st.text_input("Alasan Override (wajib bila overridden)", value="")
        if st.form_submit_button("Simpan Audit Keputusan HITL"):
            AuditLogger().log_clinician_decision(
                assessment_id=result.assessment_id,
                clinician_id=clinician_id,
                decision=decision,  # type: ignore[arg-type]
                override_reason=override_reason or None,
            )
            st.success("Keputusan klinisi tercatat secara aman (zero-PII JSONL AuditEvent).")


def page_cockpit() -> None:
    render_system_banner(MODEL_CARD)
    st.title("🩺 Cockpit Skrining Pasien (T₀)")

    preset_name = st.selectbox("Pilih Preset Kasus Klinis Terkalibrasi:", list(PRESETS.keys()), index=0)
    preset = PRESETS[preset_name]

    with st.expander("Import Opsional SATUSEHAT FHIR R4 Bundle JSON", expanded=False):
        fhir_text = st.text_area("Tempel JSON FHIR R4 Bundle (opsional):", height=120)
        if st.button("Validasi & Muat FHIR Bundle") and fhir_text.strip():
            try:
                bundle = json.loads(fhir_text)
                flags_f, elig_f, pat_f = from_fhir_bundle(bundle)
                result_f = assess_patient(flags_f, elig_f, pat_f)
                st.session_state["last_patient"] = pat_f
                st.session_state["last_result"] = result_f
                st.success("FHIR Bundle valid dan asesmen selesai dijalankan.")
            except Exception as exc:
                st.error(f"Gagal memvalidasi FHIR Bundle: {exc}")

    # Step 0: Hard Acute Red-Flag & Eligibility Gate
    st.subheader("Langkah 0 — Checklist Red-Flag SKA & Eligibilitas")
    rf1, rf2, rf3, rf4, rf5 = st.columns(5)
    acute_pain = rf1.checkbox("Nyeri dada akut >15 mnt", value=bool(preset.get("acute_chest_pain_gt_15m", False)))
    dyspnea = rf2.checkbox("Sesak saat istirahat", value=False)
    diaphoresis = rf3.checkbox("Keringat dingin", value=False)
    syncope = rf4.checkbox("Sinkop", value=False)
    instability = rf5.checkbox("Hemodinamik tidak stabil", value=False)

    el1, el2, el3, el4 = st.columns(4)
    prior_cvd = el1.checkbox("Riwayat CVD / PJK / Stroke", value=False)
    chronic_cp = el2.checkbox("Nyeri dada kronik stabil", value=False)
    pregnant = el3.checkbox("Sedang hamil", value=False)
    congenital = el4.checkbox("Kongenital / katup berat", value=False)

    acute_flags = AcuteSymptomFlags(
        acute_chest_pain_gt_15m=acute_pain,
        dyspnea_at_rest=dyspnea,
        diaphoresis=diaphoresis,
        syncope=syncope,
        hemodynamic_instability=instability,
    )
    eligibility = EligibilityContext(
        prior_cvd_history=prior_cvd,
        chronic_stable_chest_pain=chronic_cp,
        is_pregnant=pregnant,
        congenital_or_severe_valvular_hd=congenital,
    )

    if acute_flags.has_red_flag:
        # Hard safety bypass: hide calculator inputs completely
        dummy_pat = Tier1PatientInput(
            age_years=int(preset.get("age_years", 50)),
            sex=preset.get("sex", "male"),
            sbp_mmhg=float(preset.get("sbp_mmhg", 130.0)),
            dbp_mmhg=float(preset.get("dbp_mmhg", 80.0)),
            bmi_kg_m2=float(preset.get("bmi_kg_m2", 25.0)),
            smoking_status=preset.get("smoking_status", "never"),
            diabetes_hx=bool(preset.get("diabetes_hx", False)),
        )
        bypass_res = assess_patient(acute_flags, eligibility, dummy_pat, allow_live_llm=False)
        _render_assessment_panels(dummy_pat, bypass_res)
        return

    default_mode_idx = 1 if preset.get("mode") == "Tier 2 (Lab-Enhanced)" else 0
    mode_choice = st.radio(
        "Pilih Mode Input:",
        ["Tier 1 (Lab-Free)", "Tier 2 (Lab-Enhanced)"],
        index=default_mode_idx,
        horizontal=True,
    )

    with st.form("screening_form_v2"):
        st.markdown("#### Data Klinis Inti (T₀)")
        c1, c2, c3, c4 = st.columns(4)
        age_years = int(c1.number_input("Usia (tahun)", min_value=18, max_value=100, value=int(preset.get("age_years", 50))))
        sex = c2.selectbox("Jenis Kelamin", ["female", "male"], index=0 if preset.get("sex", "male") == "female" else 1)
        sbp_mmhg = float(c3.number_input("Tekanan Sistolik (mmHg)", min_value=70.0, max_value=260.0, value=float(preset.get("sbp_mmhg", 135.0))))
        dbp_mmhg = float(c4.number_input("Tekanan Diastolik (mmHg)", min_value=40.0, max_value=160.0, value=float(preset.get("dbp_mmhg", 85.0))))

        c5, c6, c7, c8 = st.columns(4)
        bmi_kg_m2 = float(c5.number_input("IMT (kg/m²)", min_value=14.0, max_value=60.0, value=float(preset.get("bmi_kg_m2", 25.5))))
        waist_cm = float(c6.number_input("Lingkar Perut (cm, 0 = kosong)", min_value=0.0, max_value=180.0, value=float(preset.get("waist_cm", 88.0))))
        smk_opts = ["never", "former", "current"]
        smoking_status = c7.selectbox("Status Merokok", smk_opts, index=smk_opts.index(preset.get("smoking_status", "never")))
        act_opts = ["sedentary", "low", "moderate", "high"]
        physical_activity = c8.selectbox("Aktivitas Fisik", act_opts, index=act_opts.index(preset.get("physical_activity", "moderate")))

        c9, c10, c11 = st.columns(3)
        diabetes_hx = c9.checkbox("Riwayat Diabetes Melitus", value=bool(preset.get("diabetes_hx", False)))
        bp_meds = c10.checkbox("Mengonsumsi Obat Antihipertensi", value=bool(preset.get("bp_meds", False)))
        family_hx = c11.checkbox("Riwayat Keluarga PJK Dini (<50 th)", value=False)

        total_chol = hdl_chol = egfr_val = creat_val = hba1c_val = uacr_val = 0.0
        statin_use = False
        if mode_choice == "Tier 2 (Lab-Enhanced)":
            st.markdown("#### Parameter Laboratorium (Tier 2 — Full-MEC)")
            l1, l2, l3, l4 = st.columns(4)
            total_chol = float(l1.number_input("Kolesterol Total (mg/dL)", min_value=80.0, max_value=500.0, value=float(preset.get("total_chol_mg_dl", 210.0))))
            hdl_chol = float(l2.number_input("HDL-C (mg/dL)", min_value=15.0, max_value=150.0, value=float(preset.get("hdl_chol_mg_dl", 48.0))))
            egfr_val = float(l3.number_input("eGFR CKD-EPI 2021 (0 = hitung dari kreatinin)", min_value=0.0, max_value=180.0, value=float(preset.get("egfr_ckdepi2021", 90.0))))
            creat_val = float(l4.number_input("Kreatinin Serum (mg/dL, opsional)", min_value=0.0, max_value=15.0, value=0.9))

            l5, l6, l7 = st.columns(3)
            hba1c_val = float(l5.number_input("HbA1c (%, 0 = tidak tersedia)", min_value=0.0, max_value=18.0, value=float(preset.get("hba1c_pct", 0.0))))
            uacr_val = float(l6.number_input("UACR (mg/g, 0 = tidak tersedia)", min_value=0.0, max_value=26000.0, value=float(preset.get("uacr_mg_g", 0.0))))
            statin_use = l7.checkbox("Mengonsumsi Statin", value=bool(preset.get("statin_use", False)))

        submitted = st.form_submit_button("🔍 Jalankan Stratifikasi Risiko CDSS v2.0", type="primary", use_container_width=True)

    if submitted:
        try:
            common: dict[str, Any] = {
                "age_years": age_years,
                "sex": sex,
                "sbp_mmhg": sbp_mmhg,
                "dbp_mmhg": dbp_mmhg,
                "bmi_kg_m2": bmi_kg_m2,
                "waist_cm": waist_cm if waist_cm > 0 else None,
                "smoking_status": smoking_status,
                "diabetes_hx": diabetes_hx,
                "bp_meds": bp_meds,
                "physical_activity": physical_activity,
                "family_hx_early_cvd": family_hx,
            }
            if mode_choice == "Tier 2 (Lab-Enhanced)":
                patient: Tier1PatientInput | Tier2PatientInput = Tier2PatientInput(
                    **common,
                    total_chol_mg_dl=total_chol,
                    hdl_chol_mg_dl=hdl_chol,
                    statin_use=statin_use,
                    egfr_ckdepi2021=egfr_val if egfr_val > 0 else None,
                    creatinine_mg_dl=creat_val if (egfr_val <= 0 and creat_val > 0) else None,
                    hba1c_pct=hba1c_val if hba1c_val > 0 else None,
                    uacr_mg_g=uacr_val if uacr_val > 0 else None,
                )
            else:
                patient = Tier1PatientInput(**common)

            result = assess_patient(acute_flags, eligibility, patient)
            st.session_state["last_patient"] = patient
            st.session_state["last_result"] = result
        except Exception as exc:
            st.error(f"Validasi input gagal: {exc}")

    if "last_result" in st.session_state and "last_patient" in st.session_state:
        st.divider()
        _render_assessment_panels(st.session_state["last_patient"], st.session_state["last_result"])


def page_tripod() -> None:
    render_system_banner(MODEL_CARD)
    st.title("📊 Evaluasi TRIPOD+AI (2024) & Fairness Audit")
    st.caption(MODEL_CARD.get("outcome_label", "10-Year Fatal CVD Mortality Risk"))

    tiers = MODEL_CARD.get("tiers", {})
    if not tiers:
        st.warning("artifacts/model_card.json belum tersedia.")
        return

    tier_choice = st.radio("Pilih Model:", ["tier2", "tier1"], format_func=lambda t: "Tier 2 (Lab-Enhanced)" if t == "tier2" else "Tier 1 (Lab-Free)", horizontal=True)
    rep = tiers[tier_choice]
    ho = rep["temporal_holdout_2007_2010"]
    disc = ho["discrimination"]
    cal = ho["calibration"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("AUROC (2007–2010)", f"{disc['auroc']:.4f}", f"95% CI {disc['auroc_ci95']}")
    k2.metric("AUPRC", f"{disc['auprc']:.4f}", f"95% CI {disc['auprc_ci95']}")
    k3.metric("O:E / Slope", f"{cal['oe_ratio']:.3f} / {cal['calibration_slope']:.3f}", f"ICI {cal['ici']:.4f}")
    k4.metric("Brier Score", f"{cal['brier_score']:.5f}", f"vs Null {ho['brier_baseline_null']:.5f}")

    c_l, c_r = st.columns(2)
    with c_l:
        st.plotly_chart(plot_calibration_loess(cal["loess_curve"], tier_choice.upper()), use_container_width=True)
    with c_r:
        st.plotly_chart(plot_decision_curve(ho["decision_curve"], tier_choice.upper()), use_container_width=True)

    st.subheader("Perbandingan Kandidat Algoritma (Temporal Holdout 2007–2010)")
    cand_df = pd.DataFrame.from_dict(rep["candidate_comparison_temporal_2007_2010"], orient="index").reset_index().rename(columns={"index": "Kandidat"})
    st.dataframe(cand_df, use_container_width=True, hide_index=True)

    if rep.get("head_to_head_vs_prevent") and rep["head_to_head_vs_prevent"].get("available"):
        h2h = rep["head_to_head_vs_prevent"]
        st.subheader("Head-to-Head vs AHA PREVENT (Subkohort Tier 2)")
        st.dataframe(
            pd.DataFrame(
                [
                    {"Model": "NHANES ML (10-Yr Fatal CVD ONLY)", **h2h["ml_fatal_cvd"]},
                    {"Model": "AHA PREVENT Base (10-Yr Total CVD)", **h2h["aha_prevent_base_total_cvd"]},
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )
        st.caption(h2h["semantic_note"])

    st.subheader("Disaggregated Fairness Audit (Sex, Strata Usia & Etnis)")
    st.dataframe(build_fairness_dataframe(rep["fairness_disaggregated"]), use_container_width=True, hide_index=True)
    asian = rep.get("nh_asian_2011_2018_evaluation", {})
    st.info(
        f"**Sub-grup Non-Hispanic Asian (NHANES 2011–2018):** N = {asian.get('n_rows', 0)}, "
        f"fatal CVD events = {asian.get('fatal_cvd_events', 0)}, "
        f"survival C-index = **{asian.get('survival_c_index')}**. {asian.get('note', '')}"
    )

    dac3 = DATASET_CARD.get("dac3_directionality_audit", {})
    if dac3:
        st.subheader(f"Audit Arah Fisiologis DAC-3 — Status: {'PASS' if dac3.get('passed') else 'FAIL'}")
        dac_df = pd.DataFrame.from_dict(dac3.get("checks", {}), orient="index").reset_index().rename(columns={"index": "Fitur"})
        st.dataframe(dac_df, use_container_width=True, hide_index=True)


def page_architecture() -> None:
    render_system_banner(MODEL_CARD)
    st.title("🏗️ Arsitektur, Privasi (UU PDP) & Standar SATUSEHAT")

    st.subheader("Arsitektur 5 Lapis (Decoupled Core)")
    layers = [
        ("Layer 0", "Eligibility, Acute Red-Flag Bypass & OOD Gate", "src/core/gates.py • src/core/ood.py — hard bypass SKA (Kepmenkes 876/2026), eksklusi WHO ICD-10 (2010), peringatan HTN berat tanpa silent clipping."),
        ("Layer 1A", "Deterministic Clinical Baselines (Total CVD 10-Th)", "src/baselines/ — AHA PREVENT (Oct 2026 erratum), ESC SCORE2-AP Very High-Risk (ID), WHO 2019 SEA, JAKVAS (Kusmana 2002), CKD-EPI 2021."),
        ("Layer 1B", "Calibrated Competing-Risk ML (Fatal CVD Only)", "src/models/ — IPCW HistGradientBoosting monotonik (skops, nol pickle) pada NHANES 1999–2018 + NCHS 2019 LMF."),
        ("Layer 2", "Exact What-If Simulator & Probability-Space SHAP", "src/baselines/router.py • src/ui/components.py — simulasi penurunan absolut & atribusi faktor pendorong."),
        ("Layer 3–4", "Hybrid RAG + Gemini 3.8 Flash + SATUSEHAT FHIR R4 + AuditEvent", "src/rag/ • src/services/ — BM25+TF-IDF, header x-goog-api-key, Zero-PII (UU PDP Ps. 56), FHIR RiskAssessment (UTC+00, 1 ICD-10/Condition)."),
    ]
    for badge, title, desc in layers:
        st.markdown(
            f'<div class="clinical-card"><span class="badge-pill badge-info">{badge}</span> <strong>{title}</strong><br/><small>{desc}</small></div>',
            unsafe_allow_html=True,
        )

    st.subheader("Kontrak Terminologi SATUSEHAT HL7 FHIR R4")
    st.dataframe(
        pd.DataFrame([{"Variabel": k, "LOINC": v} for k, v in LOINC_CODES.items()]),
        use_container_width=True,
        hide_index=True,
    )
    st.caption(f"Prefix eksklusi pencegahan sekunder WHO ICD-10 (2010): {', '.join(SECONDARY_PREVENTION_ICD10_PREFIXES)}")

    try:
        ski = load_ski_2023_reference()
        st.subheader("Konteks Epidemiologi Nasional — SKI 2023 & CKG 2026")
        st.json(ski)
    except Exception:
        pass


def page_about() -> None:
    render_system_banner(MODEL_CARD)
    st.title("👤 Profil Pengembang & Dokumentasi Model Card")
    st.markdown(
        """
        Halo! Saya **Arfi Adi Nugroho**, mahasiswa Data Science dari Politeknik Elektronika Negeri Surabaya (PENS).
        Versi **CDSS v2.0** ini merupakan rekonstruksi total dari prototipe v1 (UCI Cleveland 1988 yang telah diarsipkan di folder `legacy/`) menuju arsitektur pencegahan primer yang jujur secara semantik, patuh standar **TRIPOD+AI**, siap **SATUSEHAT HL7 FHIR R4**, dan berorientasi keselamatan pasien.

        ### 📬 Kontak & Portofolio
        - **LinkedIn**: [Arfi Adi Nugroho](https://www.linkedin.com/in/arfi-adi-nugroho-58b0a7263)
        - **GitHub**: [github.com/Arfiadi](https://github.com/Arfiadi)
        - **Email**: arfiadi13@gmail.com
        """
    )
    with st.expander("Lihat artifacts/model_card.json"):
        st.json(MODEL_CARD)
    with st.expander("Lihat data/processed/dataset_card.json"):
        st.json(DATASET_CARD)


st.sidebar.title("🫀 CDSS v2.0")
PAGES = {
    "Ringkasan Eksekutif": page_home,
    "Cockpit Skrining (T₀)": page_cockpit,
    "Evaluasi TRIPOD+AI": page_tripod,
    "Arsitektur & SATUSEHAT": page_architecture,
    "Profil & Model Card": page_about,
}
selected = st.sidebar.radio("Navigasi Modul:", list(PAGES.keys()))
st.sidebar.caption("Mode: HCP-Only • Zero-PII (UU PDP)")
PAGES[selected]()