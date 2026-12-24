"""Golden parity and clinical monotonicity tests for Layer 1A deterministic baselines."""

from __future__ import annotations

import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pytest

from src.baselines import (
    calculate_jakvas,
    calculate_prevent,
    calculate_prevent_raw,
    calculate_score2_ap_indonesia,
    calculate_score2_ap_raw,
    calculate_who2019_raw,
    calculate_who2019_sea_lab,
    calculate_who2019_sea_nonlab,
    classify_jakvas_score,
    classify_who2019_band,
    compute_egfr_ckdepi_2021,
    run_baseline_suite,
    simulate_modifiable_interventions,
    umol_l_to_mg_dl,
)
from src.core import Tier1PatientInput, Tier2PatientInput

FIXTURES = json.loads(
    (Path(__file__).parent / "fixtures" / "prevent_golden_cases.json").read_text(encoding="utf-8")
)


def _round_half_up(value: float, digits: int = 3) -> float:
    quant = Decimal("1").scaleb(-digits)
    return float(Decimal(str(value)).quantize(quant, rounding=ROUND_HALF_UP))


def _tier1_sample(**overrides) -> Tier1PatientInput:
    base = {
        "age_years": 50,
        "sex": "male",
        "sbp_mmhg": 140.0,
        "dbp_mmhg": 88.0,
        "bmi_kg_m2": 26.5,
        "smoking_status": "never",
        "diabetes_hx": False,
        "bp_meds": False,
        "physical_activity": "moderate",
    }
    base.update(overrides)
    return Tier1PatientInput(**base)


def _tier2_sample(**overrides) -> Tier2PatientInput:
    base = {
        "age_years": 50,
        "sex": "male",
        "sbp_mmhg": 140.0,
        "dbp_mmhg": 88.0,
        "bmi_kg_m2": 26.5,
        "smoking_status": "never",
        "diabetes_hx": False,
        "bp_meds": False,
        "physical_activity": "moderate",
        "total_chol_mg_dl": 210.0,
        "hdl_chol_mg_dl": 48.0,
        "statin_use": False,
        "egfr_ckdepi2021": 90.0,
    }
    base.update(overrides)
    return Tier2PatientInput(**base)


@pytest.mark.parametrize("case", FIXTURES["prevent_cases"], ids=lambda c: c["id"])
def test_prevent_golden_parity_60_values(case: dict) -> None:
    patient = Tier2PatientInput(**case["patient"])
    for outcome, expected in case["expected"].items():
        actual = calculate_prevent_raw(
            patient=patient,
            variant=case["variant"],
            horizon_years=case["horizon_years"],
            outcome=outcome,
        )
        assert abs(actual - expected) <= 5e-4, (
            f"{case['id']} {outcome}: actual={actual:.6f} expected={expected:.3f}"
        )
        assert _round_half_up(actual, 3) == expected


def test_prevent_oct2026_hba1c_erratum_explicit() -> None:
    patient = Tier2PatientInput(
        age_years=50,
        sex="female",
        sbp_mmhg=160.0,
        dbp_mmhg=90.0,
        bp_meds=True,
        total_chol_mg_dl=200.0,
        hdl_chol_mg_dl=45.0,
        statin_use=False,
        diabetes_hx=True,
        smoking_status="never",
        egfr_ckdepi2021=90.0,
        bmi_kg_m2=35.0,
        hba1c_pct=9.2,
    )
    results = calculate_prevent(patient, variant="auto", include_30yr=False)
    by_outcome = {r.outcome: r for r in results}
    assert by_outcome["total_cvd"].variant == "hba1c"
    assert _round_half_up((by_outcome["total_cvd"].risk_pct or 0.0) / 100.0, 3) == 0.181
    assert _round_half_up((by_outcome["ascvd"].risk_pct or 0.0) / 100.0, 3) == 0.112
    assert _round_half_up((by_outcome["stroke"].risk_pct or 0.0) / 100.0, 3) == 0.067


def test_prevent_suppresses_30yr_for_age_60_to_79() -> None:
    patient = _tier2_sample(age_years=65)
    results = calculate_prevent(patient, variant="base", include_30yr=True)
    yr30 = [r for r in results if r.horizon_years == 30]
    assert len(yr30) == 1
    assert yr30[0].applicable is False
    assert yr30[0].risk_pct is None
    assert any(w.code == "PREVENT_30YR_SUPPRESSED_AGE" for w in yr30[0].warnings)


def test_prevent_auto_selects_and_notes_full_exclusion() -> None:
    patient = _tier2_sample(diabetes_hx=True, hba1c_pct=8.0, uacr_mg_g=50.0)
    results = calculate_prevent(patient, variant="auto", include_30yr=False)
    total = next(r for r in results if r.outcome == "total_cvd")
    assert total.variant == "hba1c"
    assert any(w.code == "PREVENT_FULL_EXCLUDED_INDONESIA" for w in total.warnings)


def test_ckd_epi_2021_reference_and_conversion() -> None:
    # Female, age 55, Scr = 0.9 mg/dL -> 142 * (0.9/0.7)^-1.2 * 0.9938^55 * 1.012 = 75.4988
    egfr_f = compute_egfr_ckdepi_2021(creatinine_mg_dl=0.9, age_years=55, sex="female", round_int=False)
    assert abs(egfr_f - 75.498805) < 1e-4
    assert compute_egfr_ckdepi_2021(creatinine_mg_dl=0.9, age_years=55, sex="female", round_int=True) == 75.0
    # Male, age 55, Scr = 1.0 mg/dL -> 142 * (1.0/0.9)^-1.2 * 0.9938^55 * 1.0 = 88.8841
    egfr_m = compute_egfr_ckdepi_2021(creatinine_mg_dl=1.0, age_years=55, sex="male", round_int=False)
    assert abs(egfr_m - 88.884071) < 1e-4
    assert compute_egfr_ckdepi_2021(creatinine_mg_dl=1.0, age_years=55, sex="male", round_int=True) == 89.0
    # Below-kappa branch sanity check (lower Scr gives higher eGFR)
    assert compute_egfr_ckdepi_2021(0.6, 55, "female", round_int=False) > egfr_f
    assert compute_egfr_ckdepi_2021(0.7, 55, "male", round_int=False) > egfr_m
    # µmol/L conversion check
    assert abs(umol_l_to_mg_dl(88.4) - 1.0) < 1e-9
    with pytest.raises(ValueError):
        compute_egfr_ckdepi_2021(creatinine_mg_dl=0.0, age_years=50, sex="male")
    with pytest.raises(ValueError):
        umol_l_to_mg_dl(-5.0)


@pytest.mark.parametrize("case", FIXTURES["score2_ap_cases"], ids=lambda c: c["id"])
def test_score2_ap_golden_cases(case: dict) -> None:
    pct = calculate_score2_ap_raw(
        age_years=case["age_years"],
        sex=case["sex"],
        smoker=case["smoker"],
        sbp_mmhg=case["sbp_mmhg"],
        total_chol_mmol_l=case["total_chol_mmol_l"],
        hdl_chol_mmol_l=case["hdl_chol_mmol_l"],
        region=case["region"],
    )
    assert _round_half_up(pct, 1) == case["expected_pct_1dp"]
    assert round(pct) == case["expected_rounded_int_pct"]


def test_score2_ap_scope_exclusions() -> None:
    dm_res = calculate_score2_ap_indonesia(_tier2_sample(diabetes_hx=True, age_years=50))
    assert dm_res.applicable is False
    assert dm_res.risk_pct is None

    young_res = calculate_score2_ap_indonesia(_tier2_sample(diabetes_hx=False, age_years=39))
    assert young_res.applicable is False

    old_res = calculate_score2_ap_indonesia(_tier2_sample(diabetes_hx=False, age_years=70))
    assert old_res.applicable is False


def test_who2019_sea_stata_reference_parity() -> None:
    case = FIXTURES["who2019_cases"][0]
    lab = calculate_who2019_raw(
        age_years=case["age_years"],
        sex=case["sex"],
        sbp_mmhg=case["sbp_mmhg"],
        smoker=case["smoker"],
        variant="lab",
        total_chol_mmol_l=case["total_chol_mmol_l"],
        diabetes=case["diabetes"],
        scope=case["scope"],
        year=case["year"],
    )
    nonlab = calculate_who2019_raw(
        age_years=case["age_years"],
        sex=case["sex"],
        sbp_mmhg=case["sbp_mmhg"],
        smoker=case["smoker"],
        variant="nonlab",
        bmi_kg_m2=case["bmi_kg_m2"],
        scope=case["scope"],
        year=case["year"],
    )
    assert abs(lab - case["expected_lab_fraction"]) <= 1e-6
    assert abs(nonlab - case["expected_nonlab_fraction"]) <= 1e-6


def test_who2019_bands_and_scope() -> None:
    assert classify_who2019_band(4.9) == "<5% (green)"
    assert classify_who2019_band(5.0) == "5%–<10% (yellow)"
    assert classify_who2019_band(15.0) == "10%–<20% (orange)"
    assert classify_who2019_band(25.0) == "20%–<30% (red)"
    assert classify_who2019_band(30.0) == ">=30% (dark_red)"

    assert calculate_who2019_sea_lab(_tier2_sample(age_years=39)).applicable is False
    assert calculate_who2019_sea_nonlab(_tier1_sample(age_years=75)).applicable is False

    dm_warn = calculate_who2019_sea_nonlab(_tier1_sample(age_years=50, diabetes_hx=True))
    assert dm_warn.applicable is True
    assert any(w.code == "WHO2019_NONLAB_NO_DM" for w in dm_warn.warnings)


@pytest.mark.parametrize(
    "score,expected",
    [
        (-7, "low"),
        (0, "low"),
        (1, "low"),
        (2, "moderate"),
        (4, "moderate"),
        (5, "high"),
        (18, "high"),
    ],
)
def test_jakvas_boundaries_include_zero_and_one_in_low(score: int, expected: str) -> None:
    assert classify_jakvas_score(score) == expected


def test_jakvas_extreme_scores_jnc_vi_and_age_guard() -> None:
    min_patient = _tier1_sample(
        sex="female",
        age_years=30,
        sbp_mmhg=115.0,
        dbp_mmhg=75.0,
        bmi_kg_m2=21.0,
        smoking_status="never",
        diabetes_hx=False,
        physical_activity="high",
    )
    min_res = calculate_jakvas(min_patient)
    assert min_res.score_raw == -7.0
    assert min_res.risk_category == "low"

    max_patient = _tier1_sample(
        sex="male",
        age_years=64,
        sbp_mmhg=185.0,
        dbp_mmhg=112.0,
        bmi_kg_m2=31.0,
        smoking_status="current",
        diabetes_hx=True,
        physical_activity="sedentary",
    )
    max_res = calculate_jakvas(max_patient)
    assert max_res.score_raw == 18.0
    assert max_res.risk_category == "high"

    # JNC-VI takes higher grade of SBP or DBP (SBP=125 normal, DBP=102 Grade 2 -> +3)
    dbp_driven = _tier1_sample(
        sex="female",
        age_years=45,
        sbp_mmhg=125.0,
        dbp_mmhg=102.0,
        bmi_kg_m2=22.0,
        smoking_status="never",
        diabetes_hx=False,
        physical_activity="moderate",
    )
    assert calculate_jakvas(dbp_driven).score_raw == 3.0
    assert calculate_jakvas(dbp_driven).risk_category == "moderate"

    # Out of derivation age 65–79 must not silently extrapolate
    old_res = calculate_jakvas(_tier1_sample(age_years=68))
    assert old_res.applicable is False
    assert old_res.score_raw is None
    assert any(w.code == "OUT_OF_DERIVATION_AGE" for w in old_res.warnings)


@pytest.mark.parametrize("age", [35, 45, 55, 65, 72, 77])
@pytest.mark.parametrize("dm", [False, True])
def test_router_matrix_coverage_all_ages_and_tiers(age: int, dm: bool) -> None:
    t1 = run_baseline_suite(_tier1_sample(age_years=age, diabetes_hx=dm))
    assert len(t1) >= 1

    t2 = run_baseline_suite(_tier2_sample(age_years=age, diabetes_hx=dm))
    assert any(e.engine == "AHA-PREVENT" and e.horizon_years == 10 and e.applicable for e in t2)
    if 40 <= age <= 69:
        s2 = next(e for e in t2 if e.engine == "SCORE2-AP")
        assert s2.applicable is (not dm)
    if 40 <= age <= 74:
        who = next(e for e in t2 if e.engine == "WHO-2019-SEA")
        assert who.applicable is True


def test_what_if_simulator_positive_reductions() -> None:
    t2 = _tier2_sample(
        age_years=55,
        sbp_mmhg=165.0,
        dbp_mmhg=98.0,
        smoking_status="current",
        diabetes_hx=True,
        total_chol_mg_dl=250.0,
        hdl_chol_mg_dl=38.0,
        hba1c_pct=8.8,
    )
    scenarios = simulate_modifiable_interventions(t2)
    ids = {s.scenario_id for s in scenarios}
    assert {"smoking_cessation", "bp_control_125", "lipid_improvement", "hba1c_control_6_5"}.issubset(ids)
    for sc in scenarios:
        assert sc.abs_reduction_pct > 0

    t1 = _tier1_sample(age_years=50, sbp_mmhg=150.0, physical_activity="sedentary")
    t1_scenarios = simulate_modifiable_interventions(t1)
    assert any(s.scenario_id == "physical_activity_high_jakvas" and s.abs_reduction_pct == 5.0 for s in t1_scenarios)


def test_clinical_monotonicity_across_engines() -> None:
    # AHA PREVENT (base 10-yr Total CVD)
    base = _tier2_sample(age_years=50, sbp_mmhg=130.0, hdl_chol_mg_dl=55.0, egfr_ckdepi2021=90.0)
    p0 = calculate_prevent_raw(base, "base", 10, "total_cvd")
    assert calculate_prevent_raw(_tier2_sample(**{**base.model_dump(), "age_years": 60}), "base", 10, "total_cvd") > p0
    assert calculate_prevent_raw(_tier2_sample(**{**base.model_dump(), "sbp_mmhg": 160.0}), "base", 10, "total_cvd") > p0
    assert calculate_prevent_raw(_tier2_sample(**{**base.model_dump(), "smoking_status": "current"}), "base", 10, "total_cvd") > p0
    assert calculate_prevent_raw(_tier2_sample(**{**base.model_dump(), "diabetes_hx": True}), "base", 10, "total_cvd") > p0
    assert calculate_prevent_raw(_tier2_sample(**{**base.model_dump(), "hdl_chol_mg_dl": 35.0}), "base", 10, "total_cvd") > p0
    assert calculate_prevent_raw(_tier2_sample(**{**base.model_dump(), "egfr_ckdepi2021": 45.0}), "base", 10, "total_cvd") > p0

    # SCORE2-AP (Very high)
    s0 = calculate_score2_ap_raw(50, "male", 0, 130, 5.5, 1.4, region="Very high")
    assert calculate_score2_ap_raw(60, "male", 0, 130, 5.5, 1.4, region="Very high") > s0
    assert calculate_score2_ap_raw(50, "male", 0, 160, 5.5, 1.4, region="Very high") > s0
    assert calculate_score2_ap_raw(50, "male", 1, 130, 5.5, 1.4, region="Very high") > s0
    assert calculate_score2_ap_raw(50, "male", 0, 130, 5.5, 0.9, region="Very high") > s0

    # WHO 2019 SEA Lab & Non-Lab
    w_lab0 = calculate_who2019_raw(50, "male", 130, 0, variant="lab", total_chol_mmol_l=5.0, diabetes=0)
    assert calculate_who2019_raw(60, "male", 130, 0, variant="lab", total_chol_mmol_l=5.0, diabetes=0) > w_lab0
    assert calculate_who2019_raw(50, "male", 160, 0, variant="lab", total_chol_mmol_l=5.0, diabetes=0) > w_lab0
    assert calculate_who2019_raw(50, "male", 130, 1, variant="lab", total_chol_mmol_l=5.0, diabetes=0) > w_lab0
    assert calculate_who2019_raw(50, "male", 130, 0, variant="lab", total_chol_mmol_l=5.0, diabetes=1) > w_lab0

    w_nl0 = calculate_who2019_raw(50, "female", 130, 0, variant="nonlab", bmi_kg_m2=23.0)
    assert calculate_who2019_raw(60, "female", 130, 0, variant="nonlab", bmi_kg_m2=23.0) > w_nl0
    assert calculate_who2019_raw(50, "female", 160, 0, variant="nonlab", bmi_kg_m2=23.0) > w_nl0
    assert calculate_who2019_raw(50, "female", 130, 1, variant="nonlab", bmi_kg_m2=23.0) > w_nl0

    # JAKVAS
    j0 = calculate_jakvas(_tier1_sample(age_years=45, sbp_mmhg=120.0, dbp_mmhg=78.0)).score_raw
    assert j0 is not None
    assert calculate_jakvas(_tier1_sample(age_years=60, sbp_mmhg=120.0, dbp_mmhg=78.0)).score_raw > j0
    assert calculate_jakvas(_tier1_sample(age_years=45, sbp_mmhg=165.0, dbp_mmhg=78.0)).score_raw > j0
    assert calculate_jakvas(_tier1_sample(age_years=45, sbp_mmhg=120.0, dbp_mmhg=78.0, smoking_status="current")).score_raw > j0
    assert calculate_jakvas(_tier1_sample(age_years=45, sbp_mmhg=120.0, dbp_mmhg=78.0, diabetes_hx=True)).score_raw > j0
