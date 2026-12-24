"""Multi-baseline clinical routing matrix and exact deterministic What-If simulator."""

from __future__ import annotations

from src.baselines.jakvas import calculate_jakvas
from src.baselines.prevent import calculate_prevent
from src.baselines.score2_ap import calculate_score2_ap_indonesia
from src.baselines.who2019_sea import calculate_who2019_sea_lab, calculate_who2019_sea_nonlab
from src.core.constants import (
    AGE_30YR_RANGE,
    AGE_JAKVAS_DERIVATION_RANGE,
    AGE_SCORE2_AP_RANGE,
    AGE_WHO2019_RANGE,
)
from src.core.schemas import (
    BaselineRiskEstimate,
    Tier1PatientInput,
    Tier2PatientInput,
    WhatIfScenario,
)


def _tag_role(estimate: BaselineRiskEstimate, role_note: str) -> BaselineRiskEstimate:
    return estimate.model_copy(update={"notes": [role_note, *estimate.notes]})


def run_baseline_suite(
    patient: Tier1PatientInput | Tier2PatientInput,
) -> list[BaselineRiskEstimate]:
    """Execute the age-, tier-, and diabetes-stratified routing matrix across ages 30–79."""
    results: list[BaselineRiskEstimate] = []
    age = patient.age_years

    if not isinstance(patient, Tier2PatientInput):
        # Tier 1 (Lab-Free)
        if 30 <= age <= 39:
            results.append(
                _tag_role(
                    calculate_jakvas(patient),
                    "Peran: Engine Utama (Tier 1 usia 30–39; di bawah batas usia WHO 2019 40+).",
                )
            )
        elif 40 <= age <= AGE_JAKVAS_DERIVATION_RANGE[1]:
            results.append(
                _tag_role(
                    calculate_jakvas(patient),
                    "Peran: Engine Utama (Tier 1 usia 40–64; mencakup diabetes).",
                )
            )
            results.append(
                _tag_role(
                    calculate_who2019_sea_nonlab(patient),
                    "Peran: Pembanding Regional Southeast Asia (Non-Lab, tanpa variabel DM).",
                )
            )
        elif 65 <= age <= AGE_WHO2019_RANGE[1]:
            results.append(
                _tag_role(
                    calculate_who2019_sea_nonlab(patient),
                    "Peran: Engine Utama (Tier 1 usia 65–74; di atas derivasi JAKVAS).",
                )
            )
            results.append(
                _tag_role(
                    calculate_jakvas(patient),
                    "Peran: Di Luar Rentang Derivasi (tidak diekstrapolasi).",
                )
            )
        else:
            # 75–79 Tier 1: outside JAKVAS (64) and WHO 2019 (74); recommend Tier 2 lab
            results.append(
                _tag_role(
                    calculate_who2019_sea_nonlab(patient),
                    "Peran: Di Luar Rentang (usia 75–79 memerlukan pemeriksaan lab Tier 2 untuk AHA PREVENT).",
                )
            )
            results.append(
                _tag_role(
                    calculate_jakvas(patient),
                    "Peran: Di Luar Rentang Derivasi (rekomendasikan uji lab Tier 2).",
                )
            )
        return results

    # Tier 2 (Lab-Enhanced)
    include_30yr = age <= AGE_30YR_RANGE[1]
    prevent_results = calculate_prevent(patient, variant="auto", include_30yr=include_30yr)
    for est in prevent_results:
        if est.horizon_years == 10 and est.outcome == "total_cvd":
            results.append(_tag_role(est, "Peran: Engine Utama (Tier 2 — Referensi US)."))
        else:
            results.append(est)

    if AGE_SCORE2_AP_RANGE[0] <= age <= AGE_SCORE2_AP_RANGE[1]:
        score2_est = calculate_score2_ap_indonesia(patient)
        role = (
            "Peran: Pembanding Regional Utama (Indonesia — Very High-Risk)."
            if not patient.diabetes_hx
            else "Peran: Dikecualikan (SCORE2-AP tidak berlaku pada DM)."
        )
        results.append(_tag_role(score2_est, role))

    if AGE_WHO2019_RANGE[0] <= age <= AGE_WHO2019_RANGE[1]:
        results.append(
            _tag_role(
                calculate_who2019_sea_lab(patient),
                "Peran: Pembanding Regional (WHO 2019 Lab Southeast Asia).",
            )
        )

    return results


def _primary_10yr_total_cvd_pct(patient: Tier1PatientInput | Tier2PatientInput) -> tuple[str, float] | None:
    if isinstance(patient, Tier2PatientInput):
        prevent_est = next(
            (
                e
                for e in calculate_prevent(patient, variant="auto", include_30yr=False)
                if e.horizon_years == 10 and e.outcome == "total_cvd" and e.applicable and e.risk_pct is not None
            ),
            None,
        )
        if prevent_est is not None and prevent_est.risk_pct is not None:
            return f"AHA-PREVENT ({prevent_est.variant})", prevent_est.risk_pct
        return None

    who_est = calculate_who2019_sea_nonlab(patient)
    if who_est.applicable and who_est.risk_pct is not None:
        return "WHO-2019-SEA (nonlab)", who_est.risk_pct
    return None


def _build_scenario(
    scenario_id: str,
    label: str,
    description: str,
    engine_used: str,
    baseline_pct: float,
    projected_pct: float,
    notes: list[str] | None = None,
) -> WhatIfScenario:
    abs_red = round(baseline_pct - projected_pct, 4)
    rel_red = round((abs_red / baseline_pct) * 100.0, 2) if baseline_pct > 0 else 0.0
    return WhatIfScenario(
        scenario_id=scenario_id,
        label=label,
        intervention_description=description,
        engine_used=engine_used,
        baseline_risk_pct=round(baseline_pct, 4),
        projected_risk_pct=round(projected_pct, 4),
        abs_reduction_pct=abs_red,
        rel_reduction_pct=rel_red,
        notes=notes or [],
    )


def simulate_modifiable_interventions(
    patient: Tier1PatientInput | Tier2PatientInput,
) -> list[WhatIfScenario]:
    """Compute exact deterministic counterfactual risk reductions for modifiable levers."""
    scenarios: list[WhatIfScenario] = []
    baseline = _primary_10yr_total_cvd_pct(patient)

    if baseline is not None:
        engine_name, base_pct = baseline

        if patient.smoking_status == "current":
            modified = patient.model_copy(update={"smoking_status": "never"})
            proj = _primary_10yr_total_cvd_pct(modified)
            if proj is not None:
                scenarios.append(
                    _build_scenario(
                        scenario_id="smoking_cessation",
                        label="Berhenti Merokok",
                        description="Simulasi status tidak merokok aktif (efek protektif penuh sesuai persamaan).",
                        engine_used=engine_name,
                        baseline_pct=base_pct,
                        projected_pct=proj[1],
                        notes=[
                            "Catatan klinis: pada JAKVAS lokal, mantan perokok tetap memiliki poin +3 vs +4 perokok aktif."
                        ],
                    )
                )

        if patient.sbp_mmhg > 130.0:
            target_dbp = min(patient.dbp_mmhg, 80.0)
            modified = patient.model_copy(update={"sbp_mmhg": 125.0, "dbp_mmhg": target_dbp})
            proj = _primary_10yr_total_cvd_pct(modified)
            if proj is not None:
                scenarios.append(
                    _build_scenario(
                        scenario_id="bp_control_125",
                        label="Kendali Tekanan Darah (SBP → 125 mmHg)",
                        description=f"Menurunkan SBP dari {patient.sbp_mmhg:.0f} mmHg ke target 125 mmHg.",
                        engine_used=engine_name,
                        baseline_pct=base_pct,
                        projected_pct=proj[1],
                    )
                )

        if isinstance(patient, Tier2PatientInput):
            new_tc = max(130.0, patient.total_chol_mg_dl - 30.0)
            new_hdl = min(100.0, patient.hdl_chol_mg_dl + 5.0)
            if new_hdl < new_tc and (new_tc < patient.total_chol_mg_dl or new_hdl > patient.hdl_chol_mg_dl):
                modified = patient.model_copy(
                    update={"total_chol_mg_dl": new_tc, "hdl_chol_mg_dl": new_hdl}
                )
                proj = _primary_10yr_total_cvd_pct(modified)
                if proj is not None:
                    scenarios.append(
                        _build_scenario(
                            scenario_id="lipid_improvement",
                            label="Perbaikan Profil Lipid (TC -30, HDL +5 mg/dL)",
                            description=(
                                f"Kolesterol total {patient.total_chol_mg_dl:.0f} → {new_tc:.0f} mg/dL; "
                                f"HDL-C {patient.hdl_chol_mg_dl:.0f} → {new_hdl:.0f} mg/dL."
                            ),
                            engine_used=engine_name,
                            baseline_pct=base_pct,
                            projected_pct=proj[1],
                        )
                    )

            if patient.hba1c_pct is not None and patient.hba1c_pct > 7.0:
                modified = patient.model_copy(update={"hba1c_pct": 6.5})
                proj = _primary_10yr_total_cvd_pct(modified)
                if proj is not None:
                    scenarios.append(
                        _build_scenario(
                            scenario_id="hba1c_control_6_5",
                            label="Kendali Glikemik (HbA1c → 6,5%)",
                            description=f"Menurunkan HbA1c dari {patient.hba1c_pct:.1f}% ke 6,5%.",
                            engine_used=engine_name,
                            baseline_pct=base_pct,
                            projected_pct=proj[1],
                        )
                    )

    # JAKVAS physical activity lever (Tier 1 within derivation age 25–64)
    if (
        not isinstance(patient, Tier2PatientInput)
        and patient.age_years <= AGE_JAKVAS_DERIVATION_RANGE[1]
        and patient.physical_activity != "high"
    ):
        base_j = calculate_jakvas(patient)
        mod_j = calculate_jakvas(patient.model_copy(update={"physical_activity": "high"}))
        if base_j.score_raw is not None and mod_j.score_raw is not None:
            scenarios.append(
                _build_scenario(
                    scenario_id="physical_activity_high_jakvas",
                    label="Peningkatan Aktivitas Fisik → Tinggi (>7 METs)",
                    description=(
                        f"Perubahan skor JAKVAS dari {base_j.score_raw:.0f} ({base_j.risk_category}) "
                        f"ke {mod_j.score_raw:.0f} ({mod_j.risk_category}) melalui aktivitas fisik tinggi."
                    ),
                    engine_used="JAKVAS (skor poin)",
                    baseline_pct=base_j.score_raw,
                    projected_pct=mod_j.score_raw,
                    notes=[
                        "Nilai baseline/projected pada skenario ini dinyatakan dalam satuan poin JAKVAS (-7 s.d. +18), bukan persentase."
                    ],
                )
            )

    return scenarios
