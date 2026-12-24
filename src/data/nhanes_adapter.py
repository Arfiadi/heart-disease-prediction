"""CDC NHANES (1999–2018 + NCHS 2019 LMF) and modern auxiliary (2017–2023) cohort adapter."""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.base_adapter import CANONICAL_COLUMNS, BaseCohortAdapter, file_sha256
from src.data.nhanes_harmonizer import (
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
)
from src.data.nhanes_harmonizer import (
    parse_nchs_2019_lmf as parse_lmf,
)
from src.data.validators import run_dac3_directionality_audit, validate_canonical_schema

CDC_XPT_BASE = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public"
CDC_LMF_BASE = "https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage/linked_mortality"
QUANTILE_COLUMNS: tuple[str, ...] = (
    "sbp_mmhg",
    "dbp_mmhg",
    "bmi_kg_m2",
    "waist_cm",
    "total_chol_mg_dl",
    "hdl_chol_mg_dl",
    "hba1c_pct",
    "egfr_ckdepi2021",
    "uacr_mg_g",
)


@dataclass(frozen=True)
class CycleSpec:
    cycle_id: str
    begin_year: int
    files: dict[str, str]
    lmf_file: str | None
    weight_col: str = "WTMEC2YR"


PRIMARY_CYCLES: tuple[CycleSpec, ...] = (
    CycleSpec(
        cycle_id="1999-2000",
        begin_year=1999,
        files={
            "demo": "DEMO", "bpx": "BPX", "bmx": "BMX", "mcq": "MCQ", "smq": "SMQ",
            "diq": "DIQ", "bpq": "BPQ", "paq": "PAQ", "tchol": "LAB13", "hdl": "LAB13",
            "ghb": "LAB10", "biopro": "LAB18", "alb_cr": "LAB16", "rx": "RXQ_RX",
        },
        lmf_file="NHANES_1999_2000_MORT_2019_PUBLIC.dat",
    ),
    CycleSpec(
        cycle_id="2001-2002",
        begin_year=2001,
        files={
            "demo": "DEMO_B", "bpx": "BPX_B", "bmx": "BMX_B", "mcq": "MCQ_B", "smq": "SMQ_B",
            "diq": "DIQ_B", "bpq": "BPQ_B", "paq": "PAQ_B", "tchol": "L13_B", "hdl": "L13_B",
            "ghb": "L10_B", "biopro": "L40_B", "alb_cr": "L16_B", "rx": "RXQ_RX_B",
        },
        lmf_file="NHANES_2001_2002_MORT_2019_PUBLIC.dat",
    ),
    CycleSpec(
        cycle_id="2003-2004",
        begin_year=2003,
        files={
            "demo": "DEMO_C", "bpx": "BPX_C", "bmx": "BMX_C", "mcq": "MCQ_C", "smq": "SMQ_C",
            "diq": "DIQ_C", "bpq": "BPQ_C", "paq": "PAQ_C", "tchol": "L13_C", "hdl": "L13_C",
            "ghb": "L10_C", "biopro": "L40_C", "alb_cr": "L16_C", "rx": "RXQ_RX_C",
        },
        lmf_file="NHANES_2003_2004_MORT_2019_PUBLIC.dat",
    ),
    CycleSpec(
        cycle_id="2005-2006",
        begin_year=2005,
        files={
            "demo": "DEMO_D", "bpx": "BPX_D", "bmx": "BMX_D", "mcq": "MCQ_D", "smq": "SMQ_D",
            "diq": "DIQ_D", "bpq": "BPQ_D", "paq": "PAQ_D", "tchol": "TCHOL_D", "hdl": "HDL_D",
            "ghb": "GHB_D", "biopro": "BIOPRO_D", "alb_cr": "ALB_CR_D", "rx": "RXQ_RX_D",
        },
        lmf_file="NHANES_2005_2006_MORT_2019_PUBLIC.dat",
    ),
    CycleSpec(
        cycle_id="2007-2008",
        begin_year=2007,
        files={
            "demo": "DEMO_E", "bpx": "BPX_E", "bmx": "BMX_E", "mcq": "MCQ_E", "smq": "SMQ_E",
            "diq": "DIQ_E", "bpq": "BPQ_E", "paq": "PAQ_E", "tchol": "TCHOL_E", "hdl": "HDL_E",
            "ghb": "GHB_E", "biopro": "BIOPRO_E", "alb_cr": "ALB_CR_E", "rx": "RXQ_RX_E",
        },
        lmf_file="NHANES_2007_2008_MORT_2019_PUBLIC.dat",
    ),
    CycleSpec(
        cycle_id="2009-2010",
        begin_year=2009,
        files={
            "demo": "DEMO_F", "bpx": "BPX_F", "bmx": "BMX_F", "mcq": "MCQ_F", "smq": "SMQ_F",
            "diq": "DIQ_F", "bpq": "BPQ_F", "paq": "PAQ_F", "tchol": "TCHOL_F", "hdl": "HDL_F",
            "ghb": "GHB_F", "biopro": "BIOPRO_F", "alb_cr": "ALB_CR_F", "rx": "RXQ_RX_F",
        },
        lmf_file="NHANES_2009_2010_MORT_2019_PUBLIC.dat",
    ),
    CycleSpec(
        cycle_id="2011-2012",
        begin_year=2011,
        files={
            "demo": "DEMO_G", "bpx": "BPX_G", "bmx": "BMX_G", "mcq": "MCQ_G", "smq": "SMQ_G",
            "diq": "DIQ_G", "bpq": "BPQ_G", "paq": "PAQ_G", "tchol": "TCHOL_G", "hdl": "HDL_G",
            "ghb": "GHB_G", "biopro": "BIOPRO_G", "alb_cr": "ALB_CR_G", "rx": "RXQ_RX_G",
        },
        lmf_file="NHANES_2011_2012_MORT_2019_PUBLIC.dat",
    ),
    CycleSpec(
        cycle_id="2013-2014",
        begin_year=2013,
        files={
            "demo": "DEMO_H", "bpx": "BPX_H", "bmx": "BMX_H", "mcq": "MCQ_H", "smq": "SMQ_H",
            "diq": "DIQ_H", "bpq": "BPQ_H", "paq": "PAQ_H", "tchol": "TCHOL_H", "hdl": "HDL_H",
            "ghb": "GHB_H", "biopro": "BIOPRO_H", "alb_cr": "ALB_CR_H", "rx": "RXQ_RX_H",
        },
        lmf_file="NHANES_2013_2014_MORT_2019_PUBLIC.dat",
    ),
    CycleSpec(
        cycle_id="2015-2016",
        begin_year=2015,
        files={
            "demo": "DEMO_I", "bpx": "BPX_I", "bmx": "BMX_I", "mcq": "MCQ_I", "smq": "SMQ_I",
            "diq": "DIQ_I", "bpq": "BPQ_I", "paq": "PAQ_I", "tchol": "TCHOL_I", "hdl": "HDL_I",
            "ghb": "GHB_I", "biopro": "BIOPRO_I", "alb_cr": "ALB_CR_I", "rx": "RXQ_RX_I",
        },
        lmf_file="NHANES_2015_2016_MORT_2019_PUBLIC.dat",
    ),
    CycleSpec(
        cycle_id="2017-2018",
        begin_year=2017,
        files={
            "demo": "DEMO_J", "bpx": "BPXO_J", "bmx": "BMX_J", "mcq": "MCQ_J", "smq": "SMQ_J",
            "diq": "DIQ_J", "bpq": "BPQ_J", "paq": "PAQ_J", "tchol": "TCHOL_J", "hdl": "HDL_J",
            "ghb": "GHB_J", "biopro": "BIOPRO_J", "alb_cr": "ALB_CR_J", "rx": "RXQ_RX_J",
        },
        lmf_file="NHANES_2017_2018_MORT_2019_PUBLIC.dat",
    ),
)

MODERN_AUX_CYCLES: tuple[CycleSpec, ...] = (
    CycleSpec(
        cycle_id="2017-2020",
        begin_year=2017,
        files={
            "demo": "P_DEMO", "bpx": "P_BPXO", "bmx": "P_BMX", "mcq": "P_MCQ", "smq": "P_SMQ",
            "diq": "P_DIQ", "bpq": "P_BPQ", "paq": "P_PAQ", "tchol": "P_TCHOL", "hdl": "P_HDL",
            "ghb": "P_GHB", "biopro": "P_BIOPRO", "alb_cr": "P_ALB_CR", "rx": "P_RXQ_RX",
        },
        lmf_file=None,
        weight_col="WTMECPRP",
    ),
    CycleSpec(
        cycle_id="2021-2023",
        begin_year=2021,
        files={
            "demo": "DEMO_L", "bpx": "BPXO_L", "bmx": "BMX_L", "mcq": "MCQ_L", "smq": "SMQ_L",
            "diq": "DIQ_L", "bpq": "BPQ_L", "paq": "PAQ_L", "tchol": "TCHOL_L", "hdl": "HDL_L",
            "ghb": "GHB_L", "biopro": "BIOPRO_L", "alb_cr": "ALB_CR_L",
        },
        lmf_file=None,
        weight_col="WTMEC2YR",
    ),
)


def _download_file(url: str, dest: Path, retries: int = 3, timeout: int = 60) -> Path:
    """Download a remote file with retry backoff if not already cached locally."""
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "HeartDiseaseCDSS-v2/2.0"})
            tmp_path = dest.with_suffix(dest.suffix + ".tmp")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
            tmp_path.write_bytes(data)
            tmp_path.replace(dest)
            return dest
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
            time.sleep(min(2**attempt, 8))
    raise RuntimeError(f"Failed to download {url} after {retries} attempts: {last_err}")


def _read_xpt(path: Path) -> pd.DataFrame:
    df = pd.read_sas(path, format="xport", encoding="infer")
    if "SEQN" in df.columns:
        df["SEQN"] = pd.to_numeric(df["SEQN"], errors="coerce").astype("Int64")
    return df


def _merge_on_seqn(base: pd.DataFrame, other: pd.DataFrame) -> pd.DataFrame:
    if other.empty or "SEQN" not in other.columns:
        return base
    dedup = other.drop_duplicates(subset=["SEQN"])
    new_cols = [c for c in dedup.columns if c == "SEQN" or c not in base.columns]
    return base.merge(dedup[new_cols], on="SEQN", how="left")


def _extract_numeric_col(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype=float)
    return pd.to_numeric(df[col], errors="coerce").astype(float)


class NHANESAdapter(BaseCohortAdapter):
    """Ingests, harmonizes, filters, and validates CDC NHANES 1999–2018 + 2017–2023."""

    def __init__(
        self,
        raw_dir: Path | str = "data/raw/nhanes",
        output_dir: Path | str = "data/processed",
        max_workers: int = 6,
    ) -> None:
        self.raw_dir = Path(raw_dir)
        self.output_dir = Path(output_dir)
        self.max_workers = max_workers
        self._last_card: dict[str, Any] = {}

    @property
    def cohort_name(self) -> str:
        return "nhanes_1999_2018"

    def _download_tasks(self, cycles: tuple[CycleSpec, ...]) -> list[tuple[str, Path]]:
        seen: dict[Path, str] = {}
        for spec in cycles:
            cycle_dir = self.raw_dir / spec.cycle_id
            for file_stem in set(spec.files.values()):
                dest = cycle_dir / f"{file_stem}.xpt"
                seen[dest] = f"{CDC_XPT_BASE}/{spec.begin_year}/DataFiles/{file_stem}.xpt"
            if spec.lmf_file:
                dest = cycle_dir / spec.lmf_file
                seen[dest] = f"{CDC_LMF_BASE}/{spec.lmf_file}"
        return [(url, dest) for dest, url in seen.items()]

    def fetch(self) -> Path:
        """Download and cache all primary (1999–2018) and modern (2017–2023) files."""
        tasks = self._download_tasks(PRIMARY_CYCLES + MODERN_AUX_CYCLES)
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            futures = {pool.submit(_download_file, url, dest): (url, dest) for url, dest in tasks}
            for fut in as_completed(futures):
                fut.result()
        return self.raw_dir

    def _load_cycle(self, spec: CycleSpec, n_cycles_in_pool: int) -> tuple[pd.DataFrame, dict[str, int]]:
        cycle_dir = self.raw_dir / spec.cycle_id
        loaded: dict[str, pd.DataFrame] = {}
        file_cache: dict[str, pd.DataFrame] = {}
        for key, stem in spec.files.items():
            if stem not in file_cache:
                file_cache[stem] = _read_xpt(cycle_dir / f"{stem}.xpt")
            loaded[key] = file_cache[stem]

        demo = loaded["demo"].copy()
        n_total = len(demo)

        # Merge components onto DEMO
        merged = demo.copy()
        for key in ("bmx", "mcq", "smq", "diq", "bpq", "paq"):
            merged = _merge_on_seqn(merged, loaded[key])

        bp_df = extract_blood_pressure(loaded["bpx"])
        merged = _merge_on_seqn(merged, bp_df)

        # Lab tables (Full-MEC)
        tchol_df = loaded["tchol"]
        tchol_cols = [c for c in ("SEQN", "LBXTC") if c in tchol_df.columns]
        merged = _merge_on_seqn(merged, tchol_df[tchol_cols])

        hdl_df = loaded["hdl"].copy()
        hdl_df["hdl_chol_mg_dl"] = extract_hdl(hdl_df)
        merged = _merge_on_seqn(merged, hdl_df[["SEQN", "hdl_chol_mg_dl"]])

        ghb_df = loaded["ghb"]
        ghb_cols = [c for c in ("SEQN", "LBXGH") if c in ghb_df.columns]
        merged = _merge_on_seqn(merged, ghb_df[ghb_cols])

        biopro_df = loaded["biopro"].copy()
        biopro_df["creatinine_mg_dl"] = extract_creatinine(biopro_df, spec.cycle_id)
        merged = _merge_on_seqn(merged, biopro_df[["SEQN", "creatinine_mg_dl"]])

        alb_df = loaded["alb_cr"].copy()
        alb_df["uacr_mg_g"] = extract_uacr(alb_df)
        merged = _merge_on_seqn(merged, alb_df[["SEQN", "uacr_mg_g"]])

        # RXQ medications (optional in 2021-2023)
        if "rx" in loaded:
            statin_seqns, antihyp_seqns = extract_rx_medication_flags(loaded["rx"])
        else:
            statin_seqns, antihyp_seqns = None, None

        # LMF survival linkage (primary cycles only)
        if spec.lmf_file:
            lmf_df = parse_lmf(cycle_dir / spec.lmf_file)
            lmf_df["SEQN"] = pd.to_numeric(lmf_df["SEQN"], errors="coerce").astype("Int64")
            merged = _merge_on_seqn(merged, lmf_df)

        # Track CleanPP funnel
        age = _extract_numeric_col(merged, "RIDAGEYR")
        m_age = (age >= 30) & (age <= 79)
        n_age = int(m_age.sum())

        if spec.lmf_file:
            elig = _extract_numeric_col(merged, "ELIGSTAT")
            m_elig = m_age & (elig == 1)
        else:
            m_elig = m_age
        n_elig = int(m_elig.sum())

        ridstatr = _extract_numeric_col(merged, "RIDSTATR")
        ridexprg = _extract_numeric_col(merged, "RIDEXPRG")
        m_mec = m_elig & (ridstatr == 2) & (ridexprg != 1)
        n_mec = int(m_mec.sum())

        # Exclude prior CVD (all 5 MCQ160B–F must equal 2 = No)
        mcq_cols = ("MCQ160B", "MCQ160C", "MCQ160D", "MCQ160E", "MCQ160F")
        m_no_cvd = m_mec.copy()
        for col in mcq_cols:
            if col in merged.columns:
                m_no_cvd &= _extract_numeric_col(merged, col) == 2
            else:
                m_no_cvd &= False
        n_clean = int(m_no_cvd.sum())
        n_excluded_cvd = int((m_mec & ~m_no_cvd).sum())

        sub = merged.loc[m_no_cvd].copy().reset_index(drop=True)

        weight_series = _extract_numeric_col(sub, spec.weight_col) / float(n_cycles_in_pool)
        sex_series = _extract_numeric_col(sub, "RIAGENDR").map({1.0: "male", 2.0: "female"})
        family_hx_raw = _extract_numeric_col(sub, "MCQ300C")
        family_hx = pd.Series(np.nan, index=sub.index, dtype=float)
        family_hx.loc[family_hx_raw == 1] = 1.0
        family_hx.loc[family_hx_raw == 2] = 0.0

        canonical = pd.DataFrame(
            {
                "record_id": f"{spec.cycle_id}:" + sub["SEQN"].astype(str),
                "cohort_source": "nhanes_1999_2018" if spec.lmf_file else "nhanes_modern_2017_2023",
                "cycle_id": spec.cycle_id,
                "race_ethnicity": harmonize_race_ethnicity(sub),
                "survey_weight": weight_series,
                "psu": _extract_numeric_col(sub, "SDMVPSU"),
                "strata": _extract_numeric_col(sub, "SDMVSTRA"),
                "bp_device_type": sub.get("bp_device_type", "unknown"),
                "age_years": _extract_numeric_col(sub, "RIDAGEYR").astype(int),
                "sex": sex_series,
                "sbp_mmhg": _extract_numeric_col(sub, "sbp_mmhg"),
                "dbp_mmhg": _extract_numeric_col(sub, "dbp_mmhg"),
                "bmi_kg_m2": _extract_numeric_col(sub, "BMXBMI"),
                "waist_cm": _extract_numeric_col(sub, "BMXWAIST"),
                "smoking_status": harmonize_smoking(sub),
                "diabetes_hx": harmonize_diabetes(sub),
                "bp_meds": harmonize_bp_meds(sub, antihyp_seqns),
                "physical_activity": harmonize_physical_activity(sub, spec.cycle_id),
                "family_hx_early_cvd": family_hx,
                "total_chol_mg_dl": _extract_numeric_col(sub, "LBXTC"),
                "hdl_chol_mg_dl": _extract_numeric_col(sub, "hdl_chol_mg_dl"),
                "hba1c_pct": _extract_numeric_col(sub, "LBXGH"),
                "egfr_ckdepi2021": np.nan,
                "statin_use": harmonize_statin_use(sub, statin_seqns),
                "uacr_mg_g": _extract_numeric_col(sub, "uacr_mg_g"),
                "creatinine_mg_dl": _extract_numeric_col(sub, "creatinine_mg_dl"),
                "ldl_chol_mg_dl": np.nan,
                "triglycerides_mg_dl": np.nan,
                "fpg_mg_dl": np.nan,
                "followup_months": _extract_numeric_col(sub, "PERMTH_EXM") if spec.lmf_file else np.nan,
                "event_code": _extract_numeric_col(sub, "event_code") if spec.lmf_file else np.nan,
                "cvd_subcause": sub.get("cvd_subcause", "no_linkage") if spec.lmf_file else "no_linkage",
            }
        )
        canonical["egfr_ckdepi2021"] = compute_egfr_series(canonical)
        if spec.lmf_file:
            canonical["event_code"] = canonical["event_code"].astype("Int64")

        # Keep exact column order
        canonical = canonical[list(CANONICAL_COLUMNS)]
        funnel = {
            "total": n_total,
            "age_30_79": n_age,
            "eligstat_1": n_elig,
            "mec_non_pregnant": n_mec,
            "excluded_prior_cvd_or_unknown": n_excluded_cvd,
            "clean_pp": n_clean,
        }
        return canonical, funnel

    def load_canonical(self) -> pd.DataFrame:
        """Load harmonized primary NHANES 1999–2018 CleanPP cohort (with 2019 LMF)."""
        frames: list[pd.DataFrame] = []
        agg_funnel = {
            "total": 0,
            "age_30_79": 0,
            "eligstat_1": 0,
            "mec_non_pregnant": 0,
            "excluded_prior_cvd_or_unknown": 0,
            "clean_pp": 0,
        }
        per_cycle: dict[str, dict[str, int]] = {}
        for spec in PRIMARY_CYCLES:
            df_c, funnel = self._load_cycle(spec, n_cycles_in_pool=len(PRIMARY_CYCLES))
            frames.append(df_c)
            per_cycle[spec.cycle_id] = funnel
            for k, v in funnel.items():
                agg_funnel[k] += v

        combined = pd.concat(frames, ignore_index=True)
        # Drop rare rows lacking valid LMF survival status if any exist
        combined = combined.loc[combined["followup_months"].notna() & combined["event_code"].notna()].copy()
        combined["event_code"] = combined["event_code"].astype(int)

        schema_report = validate_canonical_schema(combined, require_survival=True)
        dac3_report = run_dac3_directionality_audit(combined, horizon_months=120.0)

        ev = combined["event_code"]
        fu = combined["followup_months"]
        sub_99_08 = combined.loc[
            combined["cycle_id"].isin(["1999-2000", "2001-2002", "2003-2004", "2005-2006", "2007-2008"])
        ]
        ev_99_08 = sub_99_08["event_code"]
        fu_99_08 = sub_99_08["followup_months"]
        n_cvd_10y_99_08 = int(((ev_99_08 == 1) & (fu_99_08 <= 120)).sum())

        self._last_card = {
            "cohort_name": self.cohort_name,
            "generated_at_utc": datetime.now(UTC).isoformat(),
            "outcome_type": "10y_fatal_cvd_mortality",
            "outcome_disclosure": (
                "Fatal CVD ONLY (NCHS 2019 Public-Use LMF: UCOD_LEADING 001 heart + 005 stroke). "
                "Does NOT capture non-fatal MI, non-fatal stroke, or HF hospitalization."
            ),
            "limitations": [
                "Fatal CVD only (NOT Total CVD); expected ~3-4x lower absolute incidence than PREVENT/SCORE2-AP.",
                "NCHS applies synthetic privacy perturbation to follow-up/cause on a small subset of decedents.",
                "US community cohort (1999-2018); domain shift to Indonesia 2026 requires regional baseline pairing.",
                "Fasting labs (LBXGLU, LBDLDL, LBXTR) excluded from core Tier 2 to avoid ~54% subsample loss.",
            ],
            "funnel_1999_2018": agg_funnel,
            "per_cycle_funnel": per_cycle,
            "subgroups": {
                "sex_counts": combined["sex"].value_counts(dropna=False).to_dict(),
                "age_strata_counts": {
                    "30-49": int(((combined["age_years"] >= 30) & (combined["age_years"] <= 49)).sum()),
                    "50-64": int(((combined["age_years"] >= 50) & (combined["age_years"] <= 64)).sum()),
                    "65-79": int(((combined["age_years"] >= 65) & (combined["age_years"] <= 79)).sum()),
                },
                "non_hispanic_asian_2011_2018": int((combined["race_ethnicity"] == "non_hispanic_asian").sum()),
            },
            "events_1999_2018": {
                "n_clean_pp": int(len(combined)),
                "fatal_cvd_all_followup": int((ev == 1).sum()),
                "fatal_cvd_heart_001": int((combined["cvd_subcause"] == "heart_001").sum()),
                "fatal_cvd_stroke_005": int((combined["cvd_subcause"] == "stroke_005").sum()),
                "fatal_cvd_10yr_le_120m": int(((ev == 1) & (fu <= 120)).sum()),
                "competing_non_cvd_deaths": int((ev == 3).sum()),
                "total_deaths": int(ev.isin([1, 3]).sum()),
                "competing_share_pct": round(float((ev == 3).sum() / max(ev.isin([1, 3]).sum(), 1) * 100.0), 2),
                "max_followup_months": float(fu.max()),
            },
            "uncensored_1999_2008_subcohort": {
                "n_rows": int(len(sub_99_08)),
                "fatal_cvd_10yr_le_120m": n_cvd_10y_99_08,
                "fatal_cvd_10yr_rate_pct": round(float(n_cvd_10y_99_08 / max(len(sub_99_08), 1) * 100.0), 2),
                "all_cause_deaths_10yr_le_120m": int((ev_99_08.isin([1, 3]) & (fu_99_08 <= 120)).sum()),
            },
            "schema_validation": schema_report,
            "dac3_directionality_audit": dac3_report,
        }
        return combined

    def load_modern_auxiliary(self) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Load NHANES 2017–2023 auxiliary cohort (no LMF) for drift & OOD quantile estimation."""
        frames: list[pd.DataFrame] = []
        funnels: dict[str, dict[str, int]] = {}
        for spec in MODERN_AUX_CYCLES:
            df_c, funnel = self._load_cycle(spec, n_cycles_in_pool=len(MODERN_AUX_CYCLES))
            frames.append(df_c)
            funnels[spec.cycle_id] = funnel
        combined = pd.concat(frames, ignore_index=True)
        validate_canonical_schema(combined, require_survival=False)
        summary = {
            "n_rows": int(len(combined)),
            "per_cycle_funnel": funnels,
            "non_hispanic_asian": int((combined["race_ethnicity"] == "non_hispanic_asian").sum()),
        }
        return combined, summary

    def dataset_card(self) -> dict[str, Any]:
        """Return the dataset card generated during the latest load_canonical() call."""
        return dict(self._last_card)

    def run_ingestion(
        self,
        ood_envelope_path: Path | str = "data/reference/ood_envelopes.json",
    ) -> dict[str, Any]:
        """Fetch raw data, build canonical parquets, update OOD quantiles, and write dataset card."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.fetch()

        primary_df = self.load_canonical()
        primary_path = self.output_dir / "nhanes_cleanpp_1999_2018.parquet"
        primary_df.to_parquet(primary_path, index=False)

        modern_df, modern_summary = self.load_modern_auxiliary()
        modern_path = self.output_dir / "nhanes_modern_2017_2023.parquet"
        modern_df.to_parquet(modern_path, index=False)

        # Update population quantiles in data/reference/ood_envelopes.json
        ood_path = Path(ood_envelope_path)
        envelope = json.loads(ood_path.read_text(encoding="utf-8")) if ood_path.exists() else {}
        pop_quantiles: dict[str, dict[str, float]] = {}
        for col in QUANTILE_COLUMNS:
            vals = pd.to_numeric(modern_df[col], errors="coerce").dropna()
            if len(vals) >= 100:
                qs = vals.quantile([0.01, 0.05, 0.50, 0.95, 0.99])
                pop_quantiles[col] = {
                    "p01": round(float(qs.loc[0.01]), 3),
                    "p05": round(float(qs.loc[0.05]), 3),
                    "p50": round(float(qs.loc[0.50]), 3),
                    "p95": round(float(qs.loc[0.95]), 3),
                    "p99": round(float(qs.loc[0.99]), 3),
                }
        envelope["population_quantiles"] = pop_quantiles
        envelope["population_quantiles_source"] = "CDC NHANES 2017-Mar 2020 & Aug 2021-Aug 2023 CleanPP"
        ood_path.write_text(json.dumps(envelope, indent=2) + "\n", encoding="utf-8")

        card = self.dataset_card()
        card["artifacts"] = {
            "primary_parquet": str(primary_path),
            "primary_sha256": file_sha256(primary_path),
            "modern_aux_parquet": str(modern_path),
            "modern_aux_sha256": file_sha256(modern_path),
        }
        card["modern_auxiliary_2017_2023"] = modern_summary
        card_path = self.output_dir / "dataset_card.json"
        card_path.write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
        return card


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest CDC NHANES 1999-2018 + 2019 LMF + 2017-2023 auxiliary.")
    parser.add_argument("--raw-dir", default="data/raw/nhanes", help="Cache directory for raw XPT/DAT files")
    parser.add_argument("--output-dir", default="data/processed", help="Output directory for parquet & dataset_card.json")
    parser.add_argument("--ood-envelope-path", default="data/reference/ood_envelopes.json")
    parser.add_argument("--max-workers", type=int, default=6)
    args = parser.parse_args()

    adapter = NHANESAdapter(raw_dir=args.raw_dir, output_dir=args.output_dir, max_workers=args.max_workers)
    card = adapter.run_ingestion(ood_envelope_path=args.ood_envelope_path)
    print(
        json.dumps(
            {
                "n_clean_pp": card["events_1999_2018"]["n_clean_pp"],
                "fatal_cvd_all": card["events_1999_2018"]["fatal_cvd_all_followup"],
                "competing_non_cvd": card["events_1999_2018"]["competing_non_cvd_deaths"],
                "uncensored_1999_2008": card["uncensored_1999_2008_subcohort"],
                "dac3_passed": card["dac3_directionality_audit"]["passed"],
                "modern_aux_n": card["modern_auxiliary_2017_2023"]["n_rows"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
