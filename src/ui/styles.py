"""Design system, typography, and dark-mode-safe styling tokens for CDSS v2.0."""

from __future__ import annotations

from typing import Any

import streamlit as st

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
}

.clinical-card {
    background: var(--secondary-background-color, rgba(128, 128, 128, 0.05));
    color: inherit;
    border: 1px solid rgba(128, 128, 128, 0.22);
    border-radius: 16px;
    padding: 20px 22px;
    margin-bottom: 16px;
    box-shadow: 0 4px 14px 0 rgba(0, 0, 0, 0.05);
}

.system-banner {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%);
    color: #F8FAFC;
    border-radius: 14px;
    padding: 14px 20px;
    margin-bottom: 22px;
    font-size: 0.88rem;
}

.emergency-banner {
    border: 2px solid #DC2626;
    border-left: 8px solid #DC2626;
    background-color: rgba(220, 38, 38, 0.14);
    border-radius: 12px;
    padding: 18px 22px;
    margin: 14px 0;
}

.severe-htn-banner {
    border: 1.5px solid #D97706;
    border-left: 6px solid #DC2626;
    background-color: rgba(245, 158, 11, 0.14);
    border-radius: 12px;
    padding: 14px 18px;
    margin: 12px 0;
}

.badge-pill {
    display: inline-block;
    padding: 4px 10px;
    border-radius: 9999px;
    font-weight: 600;
    font-size: 0.74rem;
    letter-spacing: 0.03em;
    text-transform: uppercase;
    margin-left: 4px;
}

.badge-danger {
    background-color: rgba(239, 68, 68, 0.2);
    color: #EF4444;
    border: 1px solid rgba(239, 68, 68, 0.35);
}

.badge-success {
    background-color: rgba(16, 185, 129, 0.2);
    color: #10B981;
    border: 1px solid rgba(16, 185, 129, 0.35);
}

.badge-info {
    background-color: rgba(59, 130, 246, 0.2);
    color: #3B82F6;
    border: 1px solid rgba(59, 130, 246, 0.35);
}

.badge-warning {
    background-color: rgba(245, 158, 11, 0.2);
    color: #F59E0B;
    border: 1px solid rgba(245, 158, 11, 0.35);
}

.action-callout {
    border-left: 4px solid #3B82F6;
    background-color: rgba(59, 130, 246, 0.1);
    border-radius: 0 12px 12px 0;
    padding: 14px 18px;
    margin: 12px 0;
}

div[data-baseweb="select"] {
    width: 100% !important;
}

div[data-baseweb="select"] > div {
    min-height: 44px !important;
    height: auto !important;
    padding-top: 2px !important;
    padding-bottom: 2px !important;
}

div[data-baseweb="select"] div,
div[data-baseweb="select"] span,
div[data-baseweb="select"] [role="button"],
div[data-baseweb="select"] [aria-selected="true"],
div[data-baseweb="select"] [data-testid="stMarkdownContainer"] p {
    white-space: normal !important;
    word-break: break-word !important;
    overflow-wrap: break-word !important;
    text-overflow: unset !important;
    overflow: visible !important;
    line-height: 1.35 !important;
}
</style>
"""


def apply_custom_styles() -> None:
    """Inject medical-grade dark-mode-safe CSS rules into Streamlit."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_system_banner(model_card: dict[str, Any] | None = None) -> None:
    """Render top CDSS v2.0 status banner reading metrics dynamically from model_card.json."""
    t2 = (model_card or {}).get("tiers", {}).get("tier2", {})
    auroc = t2.get("temporal_holdout_2007_2010", {}).get("discrimination", {}).get("auroc")
    model_name = t2.get("selected_model", "skops-model")
    ml_badge = (
        f"Fatal CVD ML: {model_name} (AUROC {auroc:.4f})"
        if isinstance(auroc, (int, float))
        else "Fatal CVD ML: Unavailable"
    )
    st.markdown(
        f"""
        <div class="system-banner">
            <div>
                <strong>🏥 Primary Care CVD CDSS v2.0</strong> • <em>HCP-Only • SATUSEHAT FHIR R4-Ready</em>
            </div>
            <div>
                <span class="badge-pill badge-info">PREVENT Oct 2026 + SCORE2-AP</span>
                <span class="badge-pill badge-success">{ml_badge}</span>
                <span class="badge-pill badge-warning">Gemini 3.8 Flash / Fallback</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
