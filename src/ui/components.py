"""Plotly visualizations, probability-space SHAP attribution, and TRIPOD+AI tables for CDSS v2.0."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.core.schemas import BaselineRiskEstimate, WhatIfScenario

FEATURE_DISPLAY_LABELS: dict[str, str] = {
    "age_years": "Usia (th)",
    "sex": "Jenis Kelamin",
    "sbp_mmhg": "Tekanan Sistolik (mmHg)",
    "dbp_mmhg": "Tekanan Diastolik (mmHg)",
    "bmi_kg_m2": "IMT (kg/m²)",
    "waist_cm": "Lingkar Perut (cm)",
    "smoking_status": "Status Merokok",
    "diabetes_hx": "Riwayat Diabetes",
    "bp_meds": "Obat Antihipertensi",
    "physical_activity": "Aktivitas Fisik",
    "family_hx_early_cvd": "Riwayat Keluarga PJK Dini",
    "total_chol_mg_dl": "Kolesterol Total (mg/dL)",
    "hdl_chol_mg_dl": "HDL-C (mg/dL)",
    "hba1c_pct": "HbA1c (%)",
    "egfr_ckdepi2021": "eGFR CKD-EPI 2021",
    "statin_use": "Penggunaan Statin",
    "uacr_mg_g": "UACR (mg/g)",
}


def plot_risk_gauge_v2(
    risk_pct: float,
    title: str = "Risiko Total CVD 10 Tahun (%)",
) -> go.Figure:
    """Render 4-zone preventive risk gauge aligned strictly with CDSS v2.0 thresholds."""
    clamped = float(max(0.0, min(50.0, risk_pct)))
    bar_color = (
        "#10B981"
        if risk_pct < 5.0
        else "#3B82F6"
        if risk_pct < 7.5
        else "#F59E0B"
        if risk_pct < 20.0
        else "#EF4444"
    )
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(risk_pct, 1),
            number={"suffix": "%", "font": {"size": 36}},
            title={"text": title, "font": {"size": 15}},
            gauge={
                "axis": {"range": [0, max(40.0, round(clamped + 5.0, -1))], "tickwidth": 1},
                "bar": {"color": bar_color},
                "steps": [
                    {"range": [0, 5.0], "color": "rgba(16, 185, 129, 0.22)"},
                    {"range": [5.0, 7.5], "color": "rgba(59, 130, 246, 0.22)"},
                    {"range": [7.5, 20.0], "color": "rgba(245, 158, 11, 0.22)"},
                    {"range": [20.0, max(40.0, round(clamped + 5.0, -1))], "color": "rgba(239, 68, 68, 0.22)"},
                ],
                "threshold": {"line": {"color": "#DC2626", "width": 3}, "thickness": 0.75, "value": 20.0},
            },
        )
    )
    fig.update_layout(height=280, margin=dict(l=20, r=20, t=50, b=10))
    return fig


def plot_regional_comparison(estimates: list[BaselineRiskEstimate]) -> go.Figure:
    """Compare 10-year Total CVD risk estimates across US vs Indonesia/SEA engines."""
    labels: list[str] = []
    values: list[float] = []
    colors: list[str] = []
    color_map = {
        "AHA-PREVENT": "#3B82F6",
        "SCORE2-AP": "#EF4444",
        "WHO-2019-SEA": "#F59E0B",
    }

    for est in estimates:
        if est.applicable and est.horizon_years == 10 and est.outcome == "total_cvd" and est.risk_pct is not None:
            labels.append(f"{est.engine}<br>({est.variant} • {est.region})")
            values.append(round(est.risk_pct, 2))
            colors.append(color_map.get(est.engine, "#64748B"))

    fig = go.Figure(
        go.Bar(
            x=labels,
            y=values,
            marker_color=colors,
            text=[f"{v:.1f}%" for v in values],
            textposition="outside",
        )
    )
    fig.update_layout(
        title="Perbandingan Estimasi 10-Th Total CVD Lintas Region (Fatal + Non-Fatal)",
        yaxis_title="Risiko 10 Tahun (%)",
        yaxis_range=[0, max(values, default=10.0) * 1.25 + 2.0],
        height=310,
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig


def compute_shap_fatal_cvd(
    pipeline: Any,
    explainer: Any,
    x_df: pd.DataFrame,
    feature_cols: list[str],
    calibrated_prob: float,
    base_rate: float = 0.0237,
) -> dict[str, float]:
    """Decompose SHAP attributions into probability-space percentage-point contributions."""
    prep = pipeline.named_steps["preprocessor"]
    x_trans = prep.transform(x_df[feature_cols])
    raw_shap = explainer.shap_values(x_trans)
    if isinstance(raw_shap, list):
        vals = np.asarray(raw_shap[-1], dtype=float).ravel()
    else:
        arr = np.asarray(raw_shap, dtype=float)
        vals = arr[0, :, -1] if arr.ndim == 3 else arr[0].ravel()

    # Map preprocessor output column order back to canonical names
    num_cols = list(prep.transformers_[0][2])
    cat_cols = list(prep.transformers_[1][2])
    ordered_cols = num_cols + cat_cols
    if len(vals) != len(ordered_cols):
        ordered_cols = feature_cols[: len(vals)]

    total_abs = float(np.sum(np.abs(vals)))
    delta_pp = (calibrated_prob - base_rate) * 100.0
    signed_sum = float(np.sum(vals))

    if abs(signed_sum) > 1e-9 and total_abs > 1e-9:
        scale = delta_pp / signed_sum
        # Guard against extreme scaling when raw sum is near zero
        pp_vals = (vals / total_abs) * abs(delta_pp) if abs(scale) > 25.0 else vals * scale
    else:
        pp_vals = np.zeros_like(vals)

    mapping: dict[str, float] = {}
    for col, val in zip(ordered_cols, pp_vals, strict=False):
        label = FEATURE_DISPLAY_LABELS.get(col, col)
        mapping[label] = round(float(val), 3)
    return mapping


def plot_shap_fatal_cvd(shap_map: dict[str, float], top_n: int = 8) -> go.Figure:
    """Plot horizontal SHAP contribution bars in probability space (10-yr Fatal CVD)."""
    ordered = sorted(shap_map.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top_n]
    ordered.reverse()
    labels = [k for k, _ in ordered]
    values = [v for _, v in ordered]
    colors = ["#EF4444" if v > 0 else "#10B981" for v in values]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.2f} poin %" for v in values],
            textposition="outside",
        )
    )
    fig.update_layout(
        title="Faktor Pendorong Risiko Mortalitas CVD 10-Th (NHANES ML)",
        xaxis_title="Kontribusi terhadap Probabilitas Mortalitas CVD 10-Th",
        height=320,
        margin=dict(l=20, r=40, t=50, b=35),
    )
    return fig


def plot_what_if_bars(scenarios: list[WhatIfScenario]) -> go.Figure:
    """Plot absolute risk reduction per modifiable intervention scenario."""
    if not scenarios:
        fig = go.Figure()
        fig.update_layout(title="Tidak ada skenario intervensi tambahan pada profil ini.", height=220)
        return fig

    pct_scenarios = [s for s in scenarios if "poin" not in s.engine_used.lower()]
    target = pct_scenarios if pct_scenarios else scenarios
    unit = "poin %" if pct_scenarios else "poin JAKVAS"

    labels = [s.label for s in target]
    reductions = [s.abs_reduction_pct for s in target]
    fig = go.Figure(
        go.Bar(
            x=labels,
            y=reductions,
            marker_color="#10B981",
            text=[f"-{v:.2f} {unit}" for v in reductions],
            textposition="outside",
        )
    )
    fig.update_layout(
        title="Simulasi Penurunan Risiko Absolut (Intervensi Termodifikasi)",
        yaxis_title=f"Penurunan Absolut ({unit})",
        yaxis_range=[0, max(reductions, default=1.0) * 1.3 + 0.5],
        height=300,
        margin=dict(l=20, r=20, t=50, b=40),
    )
    return fig


def plot_calibration_loess(loess_curve: dict[str, list[float]], tier_label: str) -> go.Figure:
    """Plot LOESS flexible calibration curve against ideal 45-degree diagonal."""
    pred = [x * 100.0 for x in loess_curve.get("predicted", [])]
    obs = [x * 100.0 for x in loess_curve.get("observed", [])]
    max_axis = max(max(pred, default=10.0), max(obs, default=10.0), 5.0) * 1.1

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0, max_axis],
            y=[0, max_axis],
            mode="lines",
            name="Kalibrasi Ideal",
            line=dict(dash="dash", color="#64748B"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=pred,
            y=obs,
            mode="lines+markers",
            name="LOESS Teramati",
            line=dict(color="#3B82F6", width=2.5),
        )
    )
    fig.update_layout(
        title=f"Kurva Kalibrasi LOESS — {tier_label}",
        xaxis_title="Probabilitas Diprediksi (%)",
        yaxis_title="Risiko Teramati (%)",
        height=320,
        margin=dict(l=20, r=20, t=50, b=30),
    )
    return fig


def plot_decision_curve(dca: dict[str, list[float]], tier_label: str) -> go.Figure:
    """Plot Decision Curve Analysis (Net Benefit) across 1%–10% Fatal CVD thresholds."""
    th = [x * 100.0 for x in dca.get("thresholds", [])]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=th, y=dca.get("net_benefit_model", []), mode="lines+markers", name="Model ML", line=dict(color="#10B981", width=2.5)))
    fig.add_trace(go.Scatter(x=th, y=dca.get("net_benefit_treat_all", []), mode="lines", name="Treat All", line=dict(color="#F59E0B", dash="dash")))
    fig.add_trace(go.Scatter(x=th, y=dca.get("net_benefit_treat_none", []), mode="lines", name="Treat None", line=dict(color="#64748B", dash="dot")))
    fig.update_layout(
        title=f"Decision Curve Analysis (Net Benefit) — {tier_label}",
        xaxis_title="Ambang Keputusan Fatal CVD 10-Th (%)",
        yaxis_title="Net Benefit",
        height=320,
        margin=dict(l=20, r=20, t=50, b=30),
    )
    return fig


def build_fairness_dataframe(fairness: dict[str, dict[str, dict[str, Any]]]) -> pd.DataFrame:
    """Flatten disaggregated fairness dict into a readable DataFrame."""
    rows: list[dict[str, Any]] = []
    dim_labels = {
        "sex": "Jenis Kelamin",
        "age_group": "Strata Usia",
        "race_ethnicity": "Ras/Etnis",
    }
    for dim, groups in fairness.items():
        for grp, stats in groups.items():
            rows.append(
                {
                    "Dimensi": dim_labels.get(dim, dim),
                    "Sub-Grup": grp,
                    "N": stats.get("n"),
                    "Events": stats.get("events"),
                    "Event Rate (%)": stats.get("event_rate_pct"),
                    "AUROC": stats.get("auroc"),
                    "O:E Ratio": stats.get("oe_ratio"),
                    "Brier": stats.get("brier_score"),
                }
            )
    return pd.DataFrame(rows)
