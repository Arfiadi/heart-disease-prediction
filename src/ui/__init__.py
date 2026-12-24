"""UI design system, charts, SHAP attribution, and report exports for CDSS v2.0."""

from src.ui.components import (
    FEATURE_DISPLAY_LABELS,
    build_fairness_dataframe,
    compute_shap_fatal_cvd,
    plot_calibration_loess,
    plot_decision_curve,
    plot_regional_comparison,
    plot_risk_gauge_v2,
    plot_shap_fatal_cvd,
    plot_what_if_bars,
)
from src.ui.report import generate_clinical_report_v2, generate_fhir_report_json, strip_markdown
from src.ui.styles import CUSTOM_CSS, apply_custom_styles, render_system_banner

__all__ = [
    "CUSTOM_CSS",
    "FEATURE_DISPLAY_LABELS",
    "apply_custom_styles",
    "build_fairness_dataframe",
    "compute_shap_fatal_cvd",
    "generate_clinical_report_v2",
    "generate_fhir_report_json",
    "plot_calibration_loess",
    "plot_decision_curve",
    "plot_regional_comparison",
    "plot_risk_gauge_v2",
    "plot_shap_fatal_cvd",
    "plot_what_if_bars",
    "render_system_banner",
    "strip_markdown",
]
