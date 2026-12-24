"""Offline unit, reporting, 4-scenario E2E, and Streamlit AppTest checks for CDSS v2.0 UI."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from streamlit.testing.v1 import AppTest

from src.core.schemas import (
    AcuteSymptomFlags,
    EligibilityContext,
    Tier1PatientInput,
    Tier2PatientInput,
)
from src.services.orchestrator import assess_patient
from src.ui.components import (
    FEATURE_DISPLAY_LABELS,
    build_fairness_dataframe,
    plot_calibration_loess,
    plot_decision_curve,
    plot_regional_comparison,
    plot_risk_gauge_v2,
    plot_shap_fatal_cvd,
    plot_what_if_bars,
)
from src.ui.report import (
    generate_clinical_report_v2,
    generate_fhir_report_json,
    strip_markdown,
)
from src.ui.styles import CUSTOM_CSS

_RAW_MD_PATTERN = re.compile(r"(\*\*|###|^\s*>\s+)", re.MULTILINE)


def _healthy_tier1() -> Tier1PatientInput:
    return Tier1PatientInput(
        age_years=38,
        sex="female",
        sbp_mmhg=116.0,
        dbp_mmhg=74.0,
        bmi_kg_m2=22.0,
        waist_cm=74.0,
        smoking_status="never",
        diabetes_hx=False,
        bp_meds=False,
        physical_activity="high",
        family_hx_early_cvd=False,
    )


def _dm_htn_tier2_hba1c_92() -> Tier2PatientInput:
    return Tier2PatientInput(
        age_years=50,
        sex="female",
        sbp_mmhg=160.0,
        dbp_mmhg=90.0,
        bmi_kg_m2=35.0,
        waist_cm=100.0,
        smoking_status="never",
        diabetes_hx=True,
        bp_meds=True,
        physical_activity="low",
        family_hx_early_cvd=False,
        total_chol_mg_dl=200.0,
        hdl_chol_mg_dl=45.0,
        statin_use=False,
        egfr_ckdepi2021=90.0,
        hba1c_pct=9.2,
    )


def _severe_htn_tier2() -> Tier2PatientInput:
    return Tier2PatientInput(
        age_years=58,
        sex="male",
        sbp_mmhg=190.0,
        dbp_mmhg=108.0,
        bmi_kg_m2=29.0,
        waist_cm=102.0,
        smoking_status="current",
        diabetes_hx=False,
        bp_meds=True,
        physical_activity="low",
        total_chol_mg_dl=235.0,
        hdl_chol_mg_dl=38.0,
        statin_use=False,
        egfr_ckdepi2021=78.0,
    )


def test_custom_css_tokens() -> None:
    """Verify typography and medical alert classes exist in CDSS v2.0 CSS."""
    assert "Plus Jakarta Sans" in CUSTOM_CSS
    assert ".clinical-card" in CUSTOM_CSS
    assert ".system-banner" in CUSTOM_CSS
    assert ".emergency-banner" in CUSTOM_CSS
    assert ".severe-htn-banner" in CUSTOM_CSS
    assert ".badge-pill" in CUSTOM_CSS


def test_ui_chart_components() -> None:
    """Verify all Plotly figures and fairness table render cleanly offline."""
    fig_low = plot_risk_gauge_v2(3.2)
    fig_high = plot_risk_gauge_v2(24.6, title="Risiko Total CVD")
    assert isinstance(fig_low, go.Figure) and fig_low.data[0].type == "indicator"
    assert fig_low.data[0].value == 3.2
    assert fig_high.data[0].value == 24.6

    patient = _dm_htn_tier2_hba1c_92()
    res = assess_patient(
        AcuteSymptomFlags(),
        EligibilityContext(),
        patient,
        allow_live_llm=False,
        log_audit=False,
    )
    fig_reg = plot_regional_comparison(res.baseline_estimates)
    assert isinstance(fig_reg, go.Figure)
    assert len(fig_reg.data[0].x) >= 1

    shap_map = {
        FEATURE_DISPLAY_LABELS["age_years"]: 1.25,
        FEATURE_DISPLAY_LABELS["sbp_mmhg"]: 0.85,
        FEATURE_DISPLAY_LABELS["hdl_chol_mg_dl"]: -0.32,
    }
    fig_shap = plot_shap_fatal_cvd(shap_map)
    assert isinstance(fig_shap, go.Figure)
    assert fig_shap.data[0].orientation == "h"

    fig_wi = plot_what_if_bars(res.what_if_scenarios)
    assert isinstance(fig_wi, go.Figure)
    fig_wi_empty = plot_what_if_bars([])
    assert isinstance(fig_wi_empty, go.Figure)

    model_card = json.loads(Path("artifacts/model_card.json").read_text(encoding="utf-8"))
    t2_holdout = model_card["tiers"]["tier2"]["temporal_holdout_2007_2010"]
    fig_cal = plot_calibration_loess(t2_holdout["calibration"]["loess_curve"], "Tier 2")
    assert isinstance(fig_cal, go.Figure) and len(fig_cal.data) == 2

    fig_dca = plot_decision_curve(t2_holdout["decision_curve"], "Tier 2")
    assert isinstance(fig_dca, go.Figure) and len(fig_dca.data) == 3

    df_fair = build_fairness_dataframe(model_card["tiers"]["tier2"]["fairness_disaggregated"])
    assert isinstance(df_fair, pd.DataFrame)
    assert not df_fair.empty
    assert {"Dimensi", "Sub-Grup", "N", "Events", "AUROC", "O:E Ratio"}.issubset(df_fair.columns)


def test_strip_markdown_and_reports_tier1_tier2() -> None:
    """Verify .txt report omits raw Markdown, keeps active inputs, and separates outcomes."""
    assert strip_markdown("### Judul\n> **Tebal** dan `kode`") == "Judul\nTebal dan kode"

    t1 = _healthy_tier1()
    res_t1 = assess_patient(
        AcuteSymptomFlags(),
        EligibilityContext(),
        t1,
        allow_live_llm=False,
        log_audit=False,
    )
    txt_t1 = generate_clinical_report_v2(t1, res_t1)
    assert _RAW_MD_PATTERN.search(txt_t1) is None
    for token in ("38 tahun", "116/74 mmHg", "22.0 kg/m2", "74.0 cm", "never", "Total CVD", "Fatal CVD", "DISCLAIMER MEDIS"):
        assert token in txt_t1, f"Missing '{token}' in Tier 1 report"

    t2 = _dm_htn_tier2_hba1c_92()
    res_t2 = assess_patient(
        AcuteSymptomFlags(),
        EligibilityContext(),
        t2,
        allow_live_llm=False,
        log_audit=False,
    )
    txt_t2 = generate_clinical_report_v2(t2, res_t2)
    assert _RAW_MD_PATTERN.search(txt_t2) is None
    for token in (
        "50 tahun",
        "160/90 mmHg",
        "35.0 kg/m2",
        "200.0 mg/dL",
        "45.0 mg/dL",
        "90.0 mL/min/1.73m2",
        "9.2%",
        "TOTAL CVD 10 TAHUN",
        "FATAL CVD MORTALITY",
        "BUKAN Total CVD",
        "DISCLAIMER MEDIS",
    ):
        assert token in txt_t2, f"Missing '{token}' in Tier 2 report"

    fhir_raw = generate_fhir_report_json(res_t2)
    fhir_obj = json.loads(fhir_raw)
    assert fhir_obj["resourceType"] == "RiskAssessment"
    assert fhir_obj["status"] == "final"
    assert fhir_obj["occurrenceDateTime"].endswith("+00:00")
    assert len(fhir_obj["prediction"]) >= 1


def test_four_clinical_scenarios_e2e() -> None:
    """Verify 4 core primary-prevention and safety-bypass scenarios headlessly."""
    # Scenario 1: Dewasa sehat Tier 1 (<5%)
    r1 = assess_patient(
        AcuteSymptomFlags(),
        EligibilityContext(),
        _healthy_tier1(),
        allow_live_llm=False,
        log_audit=False,
    )
    assert r1.gate_decision.eligible is True
    assert r1.gate_decision.status == "eligible_tier1"
    jakvas_est = next((e for e in r1.baseline_estimates if e.engine == "JAKVAS" and e.applicable), None)
    assert jakvas_est is not None
    assert jakvas_est.risk_category == "low"
    assert jakvas_est.score_raw is not None and jakvas_est.score_raw <= 1.0
    assert r1.ml_fatal_risk is not None
    assert r1.ml_fatal_risk.risk_pct < 5.0

    # Scenario 2: DM + HTN Tier 2 (HbA1c=9.2% triggers hba1c variant & Oct 2026 erratum 18.1%)
    r2 = assess_patient(
        AcuteSymptomFlags(),
        EligibilityContext(),
        _dm_htn_tier2_hba1c_92(),
        allow_live_llm=False,
        log_audit=False,
    )
    assert r2.gate_decision.eligible is True
    prevent_est = next(
        (e for e in r2.baseline_estimates if e.engine == "AHA-PREVENT" and e.applicable),
        None,
    )
    assert prevent_est is not None
    assert prevent_est.variant == "hba1c"
    assert prevent_est.risk_pct is not None
    assert round(prevent_est.risk_pct, 1) == 18.1

    # Scenario 3: Severe HTN (SBP=190) -> alert + exercise contraindication
    r3 = assess_patient(
        AcuteSymptomFlags(),
        EligibilityContext(),
        _severe_htn_tier2(),
        allow_live_llm=False,
        log_audit=False,
    )
    gate_codes = {w.code for w in r3.gate_decision.warnings}
    assert "SEVERE_HTN_ALERT" in gate_codes
    assert r3.advisory is not None
    assert "SEVERE_HTN_EXERCISE_CONTRAINDICATION" in r3.advisory.get("contraindication_flags", [])

    # Scenario 4: Acute chest pain >15m -> SKA emergency bypass
    r4 = assess_patient(
        AcuteSymptomFlags(acute_chest_pain_gt_15m=True),
        EligibilityContext(),
        _healthy_tier1(),
        allow_live_llm=False,
        log_audit=False,
    )
    assert r4.gate_decision.eligible is False
    assert r4.gate_decision.status == "bypass_acute_ska"
    combined_bypass = " ".join(
        filter(
            None,
            [
                r4.gate_decision.reason,
                r4.gate_decision.escalation_action,
                r4.gate_decision.routing_note,
            ],
        )
    )
    assert "HK.01.07/MENKES/876/2026" in combined_bypass
    assert r4.ml_fatal_risk is None
    assert r4.advisory is None


def test_streamlit_apptest_smoke() -> None:
    """Verify app.py boots in Streamlit AppTest without uncaught exceptions."""
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(app_path).run(timeout=30)
    assert len(at.exception) == 0, f"Unexpected Streamlit exception: {at.exception}"
