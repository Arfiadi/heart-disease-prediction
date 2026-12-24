"""Offline-safe unit tests for NHANES ingestion, harmonization, schema validation, and DAC-3 audit."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.nhanes_harmonizer import (
    calibrate_creatinine,
    compute_egfr_series,
    extract_blood_pressure,
    extract_creatinine,
    extract_hdl,
    extract_rx_medication_flags,
    extract_uacr,
    harmonize_bp_meds,
    harmonize_diabetes,
    harmonize_physical_activity,
    harmonize_race_ethnicity,
    harmonize_smoking,
    harmonize_statin_use,
    parse_nchs_2019_lmf,
)
from src.data.reference_loaders import Ifls5ReferenceAdapter, load_ski_2023_reference
from src.data.validators import run_dac3_directionality_audit, validate_canonical_schema


def _lmf_line(seqn: int, elig: str, mort: str, ucod: str, dm: str, htn: str, p_int: str, p_exm: str) -> str:
    buf = [" "] * 48
    buf[0:6] = list(f"{seqn:05d} ")
    buf[14] = elig
    buf[15] = mort
    buf[16:19] = list(f"{ucod:<3s}")
    buf[19] = dm
    buf[20] = htn
    buf[42:45] = list(f"{p_int:<3s}")
    buf[45:48] = list(f"{p_exm:<3s}")
    return "".join(buf).rstrip(" ")


def test_parse_nchs_2019_lmf_including_short_lines() -> None:
    raw = "\n".join(
        [
            _lmf_line(1, "2", ".", ".", ".", ".", ".", "."),
            _lmf_line(2, "1", "0", "", ".", ".", "147", "146"),
            _lmf_line(3, "1", "1", "001", "0", "1", "43", "42"),  # len 47 (2-digit exm!)
            _lmf_line(4, "1", "1", "005", "1", "0", "10", "8"),   # len 46 (1-digit exm!)
            _lmf_line(5, "1", "1", "002", "0", "0", "218", "217"),
        ]
    )
    df = parse_nchs_2019_lmf(raw).set_index("SEQN")
    assert len(df) == 5
    assert np.isnan(df.loc[1, "PERMTH_EXM"])
    assert df.loc[2, "event_code"] == 0 and df.loc[2, "PERMTH_EXM"] == 146
    assert df.loc[3, "event_code"] == 1 and df.loc[3, "cvd_subcause"] == "heart_001" and df.loc[3, "PERMTH_EXM"] == 42
    assert df.loc[4, "event_code"] == 1 and df.loc[4, "cvd_subcause"] == "stroke_005" and df.loc[4, "PERMTH_EXM"] == 8
    assert df.loc[5, "event_code"] == 3 and df.loc[5, "cvd_subcause"] == "non_cvd"


def test_creatinine_calibration_and_lbdscr_fallback() -> None:
    s = pd.Series([1.0, 2.0])
    assert np.allclose(calibrate_creatinine(s, "1999-2000"), [1.160, 2.173])
    assert np.allclose(calibrate_creatinine(s, "2005-2006"), [0.962, 1.940])
    assert np.allclose(calibrate_creatinine(s, "2001-2002"), [1.0, 2.0])
    assert np.allclose(calibrate_creatinine(s, "2017-2018"), [1.0, 2.0])

    df_01 = pd.DataFrame({"LBDSCR": [0.9, 1.2]})
    assert np.allclose(extract_creatinine(df_01, "2001-2002"), [0.9, 1.2])


def test_cross_cycle_hdl_uacr_bp_and_structural_skips() -> None:
    assert list(extract_hdl(pd.DataFrame({"LBDHDL": [45.0]}))) == [45.0]
    assert list(extract_hdl(pd.DataFrame({"LBXHDD": [52.0]}))) == [52.0]
    assert list(extract_hdl(pd.DataFrame({"LBDHDD": [60.0], "LBDHDL": [45.0]}))) == [60.0]

    assert np.allclose(extract_uacr(pd.DataFrame({"URXUMA": [30.0], "URXUCR": [100.0]})), [30.0])
    assert np.allclose(extract_uacr(pd.DataFrame({"URDACT": [12.5], "URXUMA": [1.0], "URXUCR": [1.0]})), [12.5])

    bp_merc = extract_blood_pressure(
        pd.DataFrame({"SEQN": [1], "BPXSY1": [130], "BPXSY2": [140], "BPXDI1": [0], "BPXDI2": [80]})
    )
    assert bp_merc.loc[0, "bp_device_type"] == "mercury"
    assert bp_merc.loc[0, "sbp_mmhg"] == 135.0
    assert bp_merc.loc[0, "dbp_mmhg"] == 80.0

    bp_osc = extract_blood_pressure(
        pd.DataFrame({"SEQN": [2], "BPXOSY1": [120], "BPXOSY2": [124], "BPXODI1": [76], "BPXODI2": [78]})
    )
    assert bp_osc.loc[0, "bp_device_type"] == "oscillometric"
    assert bp_osc.loc[0, "sbp_mmhg"] == 122.0
    assert bp_osc.loc[0, "dbp_mmhg"] == 77.0

    # Structural skips for smoking & bp_meds
    q_df = pd.DataFrame(
        {
            "SEQN": [10, 11, 12],
            "SMQ020": [2, 1, 1],
            "SMQ040": [np.nan, 1, 3],
            "DIQ010": [1, 2, 3],
            "BPQ020": [2, 1, 1],
            "BPQ050A": [np.nan, 1, 2],
            "BPQ080": [2, 1, 1],
            "BPQ100D": [np.nan, 2, 2],
        }
    )
    assert list(harmonize_smoking(q_df)) == ["never", "current", "former"]
    assert list(harmonize_diabetes(q_df)) == [1.0, 0.0, 0.0]

    rx_df = pd.DataFrame({"SEQN": [12, 12], "RXDDRUG": [b"ATORVASTATIN", b"LISINOPRIL"]})
    statins, antihyp = extract_rx_medication_flags(rx_df)
    assert statins == {12} and antihyp == {12}
    assert list(harmonize_bp_meds(q_df, antihyp)) == [0.0, 1.0, 1.0]
    assert list(harmonize_statin_use(q_df, statins)) == [0.0, 0.0, 1.0]

    rx_99 = pd.DataFrame({"SEQN": [99], "RXD240B": ["SIMVASTATIN"]})
    s99, a99 = extract_rx_medication_flags(rx_99)
    assert s99 == {99} and a99 == set()

    # Physical activity across 3 eras
    assert list(harmonize_physical_activity(pd.DataFrame({"PAD200": [1, 2], "PAD320": [2, 1], "PAQ180": [2, 2]}), "1999-2000")) == ["high", "moderate"]
    assert list(harmonize_physical_activity(pd.DataFrame({"PAQ605": [2, 2], "PAQ620": [2, 2], "PAQ635": [1, 2], "PAQ650": [1, 2], "PAQ665": [2, 2]}), "2011-2012")) == ["high", "sedentary"]
    assert list(harmonize_physical_activity(pd.DataFrame({"PAD790Q": [3, 0], "PAD810Q": [0, 2]}), "2021-2023")) == ["moderate", "high"]

    race = harmonize_race_ethnicity(pd.DataFrame({"RIDRETH3": [6, 3]}))
    assert list(race) == ["non_hispanic_asian", "non_hispanic_white"]

    egfr = compute_egfr_series(pd.DataFrame({"creatinine_mg_dl": [0.9], "age_years": [55], "sex": ["female"]}))
    assert abs(egfr.iloc[0] - 75.498805) < 1e-4


def _synthetic_canonical(n: int = 80, invert_label: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    age = rng.integers(32, 78, size=n)
    sex = rng.choice(["male", "female"], size=n)
    sbp = rng.normal(132, 18, size=n).clip(95, 195)
    dbp = (sbp - rng.uniform(35, 55, size=n)).clip(55, 115)
    bmi = rng.normal(27, 5, size=n).clip(18, 42)
    waist = rng.normal(92, 12, size=n).clip(65, 135)
    smk = rng.choice(["never", "former", "current"], size=n, p=[0.5, 0.25, 0.25])
    dm = rng.binomial(1, 0.15, size=n).astype(float)
    hdl = rng.normal(52, 13, size=n).clip(22, 95)
    egfr = np.clip(115 - 0.55 * (age - 30) + rng.normal(0, 10, size=n), 25, 130)

    logit = (
        0.09 * (age - 55)
        + 0.04 * (sbp - 130)
        + 1.2 * (smk == "current").astype(float)
        + 1.3 * dm
        - 0.04 * (hdl - 50)
        - 0.03 * (egfr - 85)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    y = (prob > np.quantile(prob, 0.72)).astype(int)
    if invert_label:
        y = 1 - y

    return pd.DataFrame(
        {
            "record_id": [f"syn:{i}" for i in range(n)],
            "cohort_source": "synthetic",
            "cycle_id": "2001-2002",
            "race_ethnicity": "non_hispanic_asian",
            "survey_weight": 1.0,
            "psu": 1.0,
            "strata": 1.0,
            "bp_device_type": "mercury",
            "age_years": age,
            "sex": sex,
            "sbp_mmhg": sbp,
            "dbp_mmhg": dbp,
            "bmi_kg_m2": bmi,
            "waist_cm": waist,
            "smoking_status": smk,
            "diabetes_hx": dm,
            "bp_meds": rng.binomial(1, 0.25, size=n).astype(float),
            "physical_activity": rng.choice(["sedentary", "low", "moderate", "high"], size=n),
            "family_hx_early_cvd": rng.binomial(1, 0.1, size=n).astype(float),
            "total_chol_mg_dl": rng.normal(205, 35, size=n).clip(130, 320),
            "hdl_chol_mg_dl": hdl,
            "hba1c_pct": rng.normal(5.7, 0.9, size=n).clip(4.5, 12.0),
            "egfr_ckdepi2021": egfr,
            "statin_use": rng.binomial(1, 0.15, size=n).astype(float),
            "uacr_mg_g": rng.lognormal(2.0, 0.8, size=n),
            "followup_months": np.where(y == 1, 60.0, 140.0),
            "event_code": y,
            "cvd_subcause": np.where(y == 1, "heart_001", "alive"),
        }
    )


def test_schema_validator_rejects_banned_and_duplicates() -> None:
    df = _synthetic_canonical(20)
    assert validate_canonical_schema(df)["passed"] is True

    for col in ("ca", "thal", "oldpeak", "ccta_stenosis"):
        bad = df.copy()
        bad[col] = 0
        with pytest.raises(ValueError, match="Banned"):
            validate_canonical_schema(bad)

    dup = pd.concat([df.iloc[[0]], df], ignore_index=True)
    with pytest.raises(ValueError, match="not unique"):
        validate_canonical_schema(dup)


def test_dac3_catches_inverted_labels() -> None:
    good = run_dac3_directionality_audit(_synthetic_canonical(100, invert_label=False))
    assert good["passed"] is True

    bad = run_dac3_directionality_audit(_synthetic_canonical(100, invert_label=True))
    assert bad["passed"] is False


def test_reference_loaders() -> None:
    ski = load_ski_2023_reference()
    assert ski["prevalence_pct"]["hypertension_measured_18plus"] == 30.8
    ifls = Ifls5ReferenceAdapter(local_dir="/nonexistent/ifls5_dir")
    assert ifls.status()["available"] is False


def test_real_dataset_card_if_present() -> None:
    card_path = Path("data/processed/dataset_card.json")
    if not card_path.exists():
        pytest.skip("dataset_card.json not generated in this environment")
    card = json.loads(card_path.read_text(encoding="utf-8"))
    assert card["outcome_type"] == "10y_fatal_cvd_mortality"
    assert card["schema_validation"]["passed"] is True
    assert card["events_1999_2018"]["n_clean_pp"] >= 33000
    assert card["events_1999_2018"]["competing_non_cvd_deaths"] > 2000
