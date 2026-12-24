"""Cross-cycle harmonizers for CDC NHANES (1999–2023) and NCHS 2019 Public-Use LMF."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.baselines.ckd_epi import compute_egfr_ckdepi_2021

# Medication keyword patterns for RXQ_RX scanning (uppercase generic names).
_STATIN_PATTERN = re.compile(r"STATIN\b", re.IGNORECASE)
_ANTIHYP_PATTERN = re.compile(
    r"\b(?:"
    r"LISINOPRIL|ENALAPRIL|RAMIPRIL|CAPTOPRIL|BENAZEPRIL|QUINAPRIL|FOSINOPRIL|PERINDOPRIL|TRANDOLAPRIL|"
    r"LOSARTAN|VALSARTAN|IRBESARTAN|OLMESARTAN|CANDESARTAN|TELMISARTAN|AZILSARTAN|"
    r"AMLODIPINE|NIFEDIPINE|DILTIAZEM|VERAPAMIL|FELODIPINE|NICARDIPINE|ISRADIPINE|NISOLDIPINE|"
    r"HYDROCHLOROTHIAZIDE|CHLORTHALIDONE|INDAPAMIDE|METOLAZONE|TRIAMTERENE|"
    r"METOPROLOL|ATENOLOL|CARVEDILOL|BISOPROLOL|PROPRANOLOL|LABETALOL|NEBIVOLOL|NADOLOL|ACEBUTOLOL|"
    r"FUROSEMIDE|TORSEMIDE|BUMETANIDE|SPIRONOLACTONE|EPLERENONE|"
    r"CLONIDINE|DOXAZOSIN|PRAZOSIN|TERAZOSIN|HYDRALAZINE|MINOXIDIL|METHYLDOPA|ALISKIREN"
    r")\b",
    re.IGNORECASE,
)


def _to_numeric_clean(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _parse_optional_int(raw: str) -> float:
    text = raw.strip()
    if not text or text == ".":
        return np.nan
    try:
        return float(int(text))
    except ValueError:
        return np.nan


def parse_nchs_2019_lmf(source: Path | str) -> pd.DataFrame:
    """Parse NCHS 2019 Public-Use Linked Mortality File (fixed-width ASCII).

    Positions match NCHS R_ReadInProgramAllSurveys.R (1-indexed converted to 0-indexed slices):
    - SEQN: 1-6       [0:6]
    - ELIGSTAT: 15    [14:15]
    - MORTSTAT: 16    [15:16]
    - UCOD_LEADING: 17-19 [16:19]
    - DIABETES: 20    [19:20]
    - HYPERTEN: 21    [20:21]
    - PERMTH_INT: 43-45 [42:45]
    - PERMTH_EXM: 46-48 [45:48]
    """
    lines = (
        Path(source).read_text(encoding="utf-8", errors="ignore").splitlines()
        if isinstance(source, Path) or (isinstance(source, str) and "\n" not in source and Path(source).exists())
        else str(source).splitlines()
    )

    records: list[dict[str, object]] = []
    for line in lines:
        if len(line) < 16:
            continue
        seqn_raw = line[0:6].strip()
        if not seqn_raw.isdigit():
            continue
        elig = _parse_optional_int(line[14:15])
        mort = _parse_optional_int(line[15:16])
        ucod = line[16:19].strip() if len(line) >= 19 else ""
        if ucod == ".":
            ucod = ""
        diabetes_mcod = _parse_optional_int(line[19:20]) if len(line) >= 20 else np.nan
        hyperten_mcod = _parse_optional_int(line[20:21]) if len(line) >= 21 else np.nan
        permth_int = _parse_optional_int(line[42:45]) if len(line) > 42 else np.nan
        permth_exm = _parse_optional_int(line[45:48]) if len(line) > 45 else np.nan

        if mort == 0.0:
            event_code: float = 0.0
            cvd_subcause = "alive"
        elif mort == 1.0 and ucod in {"001", "005"}:
            event_code = 1.0
            cvd_subcause = "heart_001" if ucod == "001" else "stroke_005"
        elif mort == 1.0:
            event_code = 3.0
            cvd_subcause = "non_cvd"
        else:
            event_code = np.nan
            cvd_subcause = "unknown"

        records.append(
            {
                "SEQN": int(seqn_raw),
                "ELIGSTAT": elig,
                "MORTSTAT": mort,
                "UCOD_LEADING": ucod or None,
                "DIABETES_MCOD": diabetes_mcod,
                "HYPERTEN_MCOD": hyperten_mcod,
                "PERMTH_INT": permth_int,
                "PERMTH_EXM": permth_exm,
                "event_code": event_code,
                "cvd_subcause": cvd_subcause,
            }
        )

    return pd.DataFrame.from_records(records)


def calibrate_creatinine(scr: pd.Series, cycle_id: str) -> pd.Series:
    """Apply CDC Deming regression standardization for serum creatinine.

    Verified verbatim from CDC documentation:
    - 1999-2000 (LAB18.htm): Standard Cr = 1.013 * NHANES Cr + 0.147
    - 2005-2006 (BIOPRO_D.htm): Standard Cr = 0.978 * NHANES Cr - 0.016
    """
    vals = _to_numeric_clean(scr).astype(float)
    if cycle_id == "1999-2000":
        return 1.013 * vals + 0.147
    if cycle_id == "2005-2006":
        return 0.978 * vals - 0.016
    return vals


def extract_creatinine(biopro_df: pd.DataFrame, cycle_id: str) -> pd.Series:
    """Extract and calibrate serum creatinine (handles LBDSCR in 2001-2002 L40_B.xpt)."""
    if "LBXSCR" in biopro_df.columns:
        raw = biopro_df["LBXSCR"]
    elif "LBDSCR" in biopro_df.columns:
        raw = biopro_df["LBDSCR"]
    else:
        return pd.Series(np.nan, index=biopro_df.index, dtype=float)
    calibrated = calibrate_creatinine(raw, cycle_id)
    return calibrated.where(calibrated > 0, np.nan)


def extract_hdl(df: pd.DataFrame) -> pd.Series:
    """Extract HDL cholesterol across NHANES naming eras (LBDHDD / LBXHDD / LBDHDL)."""
    for col in ("LBDHDD", "LBXHDD", "LBDHDL"):
        if col in df.columns:
            return _to_numeric_clean(df[col]).astype(float)
    return pd.Series(np.nan, index=df.index, dtype=float)


def extract_uacr(df: pd.DataFrame) -> pd.Series:
    """Extract urine albumin-to-creatinine ratio (mg/g) using URDACT or 100*URXUMA/URXUCR."""
    if "URDACT" in df.columns:
        urdact = _to_numeric_clean(df["URDACT"]).astype(float)
        if urdact.notna().any():
            return urdact.where(urdact > 0, np.nan)
    if "URXUMA" in df.columns and "URXUCR" in df.columns:
        uma = _to_numeric_clean(df["URXUMA"]).astype(float)
        ucr = _to_numeric_clean(df["URXUCR"]).astype(float)
        ratio = np.where((ucr > 0) & (uma >= 0), 100.0 * uma / ucr, np.nan)
        return pd.Series(ratio, index=df.index, dtype=float)
    return pd.Series(np.nan, index=df.index, dtype=float)


def extract_blood_pressure(bpx_df: pd.DataFrame) -> pd.DataFrame:
    """Harmonize mercury (BPXSY/DI) and oscillometric (BPXOSY/DI) BP readings."""
    if any(c in bpx_df.columns for c in ("BPXOSY1", "BPXOSY2", "BPXOSY3")):
        sy_cols = [c for c in ("BPXOSY1", "BPXOSY2", "BPXOSY3", "BPXOSY4") if c in bpx_df.columns]
        di_cols = [c for c in ("BPXODI1", "BPXODI2", "BPXODI3", "BPXODI4") if c in bpx_df.columns]
        device = "oscillometric"
    else:
        sy_cols = [c for c in ("BPXSY1", "BPXSY2", "BPXSY3", "BPXSY4") if c in bpx_df.columns]
        di_cols = [c for c in ("BPXDI1", "BPXDI2", "BPXDI3", "BPXDI4") if c in bpx_df.columns]
        device = "mercury"

    if not sy_cols or not di_cols:
        return pd.DataFrame(
            {
                "SEQN": bpx_df["SEQN"],
                "sbp_mmhg": np.nan,
                "dbp_mmhg": np.nan,
                "bp_device_type": device,
            }
        )

    sy_df = bpx_df[sy_cols].apply(_to_numeric_clean)
    sy_df = sy_df.where(sy_df > 0, np.nan)
    di_df = bpx_df[di_cols].apply(_to_numeric_clean)
    di_df = di_df.where(di_df > 0, np.nan)

    sbp_mean = sy_df.mean(axis=1)
    dbp_mean = di_df.mean(axis=1)
    dbp_mean = dbp_mean.where((sbp_mean.isna()) | (dbp_mean < sbp_mean), np.nan)

    return pd.DataFrame(
        {
            "SEQN": bpx_df["SEQN"],
            "sbp_mmhg": sbp_mean.astype(float),
            "dbp_mmhg": dbp_mean.astype(float),
            "bp_device_type": device,
        }
    )


def harmonize_smoking(df: pd.DataFrame) -> pd.Series:
    """Harmonize SMQ020/SMQ040 with structural skip (SMQ020 == 2 -> never)."""
    smq020 = _to_numeric_clean(df["SMQ020"]) if "SMQ020" in df.columns else pd.Series(np.nan, index=df.index)
    smq040 = _to_numeric_clean(df["SMQ040"]) if "SMQ040" in df.columns else pd.Series(np.nan, index=df.index)

    out = pd.Series(pd.NA, index=df.index, dtype="object")
    out.loc[smq020 == 2] = "never"
    out.loc[(smq020 == 1) & (smq040.isin([1, 2]))] = "current"
    out.loc[(smq020 == 1) & (smq040 == 3)] = "former"
    return out


def harmonize_diabetes(df: pd.DataFrame) -> pd.Series:
    """Harmonize DIQ010 (1 -> 1.0; 2/3 -> 0.0)."""
    if "DIQ010" not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype=float)
    diq010 = _to_numeric_clean(df["DIQ010"])
    out = pd.Series(np.nan, index=df.index, dtype=float)
    out.loc[diq010 == 1] = 1.0
    out.loc[diq010.isin([2, 3])] = 0.0
    return out


def _decode_drug_series(series: pd.Series) -> pd.Series:
    return series.map(
        lambda x: x.decode("latin-1").upper()
        if isinstance(x, (bytes, bytearray))
        else (str(x).upper() if pd.notna(x) else "")
    )


def extract_rx_medication_flags(rx_df: pd.DataFrame | None) -> tuple[set[int], set[int]]:
    """Scan RXQ_RX medication table (RXDDRUG or RXD240B) for statins and antihypertensives."""
    if rx_df is None or rx_df.empty or "SEQN" not in rx_df.columns:
        return set(), set()

    drug_col = next((c for c in ("RXDDRUG", "RXD240B") if c in rx_df.columns), None)
    if drug_col is None:
        return set(), set()

    drugs = _decode_drug_series(rx_df[drug_col])
    seqns = pd.to_numeric(rx_df["SEQN"], errors="coerce")
    valid = seqns.notna()
    drugs = drugs.loc[valid]
    seqns = seqns.loc[valid].astype(int)

    statin_seqns = set(seqns.loc[drugs.str.contains(_STATIN_PATTERN, na=False)].tolist())
    antihyp_seqns = set(seqns.loc[drugs.str.contains(_ANTIHYP_PATTERN, na=False)].tolist())
    return statin_seqns, antihyp_seqns


def harmonize_bp_meds(
    df: pd.DataFrame,
    antihyp_seqns: set[int] | None = None,
) -> pd.Series:
    """Harmonize antihypertensive use (BPQ050A / BPQ150 + structural skip BPQ020==2 + RXQ_RX)."""
    bpq020 = _to_numeric_clean(df["BPQ020"]) if "BPQ020" in df.columns else pd.Series(np.nan, index=df.index)
    med_col = "BPQ050A" if "BPQ050A" in df.columns else ("BPQ150" if "BPQ150" in df.columns else None)
    bp_med = _to_numeric_clean(df[med_col]) if med_col else pd.Series(np.nan, index=df.index)

    out = pd.Series(np.nan, index=df.index, dtype=float)
    out.loc[bpq020 == 2] = 0.0
    out.loc[bp_med == 2] = 0.0
    out.loc[bp_med == 1] = 1.0
    if antihyp_seqns and "SEQN" in df.columns:
        seqns = pd.to_numeric(df["SEQN"], errors="coerce")
        out.loc[seqns.isin(antihyp_seqns)] = 1.0
    return out


def harmonize_statin_use(
    df: pd.DataFrame,
    statin_seqns: set[int] | None = None,
) -> pd.Series:
    """Harmonize lipid-lowering/statin use (BPQ100D / BPQ101D + BPQ080==2 skip + RXQ_RX)."""
    bpq080 = _to_numeric_clean(df["BPQ080"]) if "BPQ080" in df.columns else pd.Series(np.nan, index=df.index)
    med_col = "BPQ100D" if "BPQ100D" in df.columns else ("BPQ101D" if "BPQ101D" in df.columns else None)
    chol_med = _to_numeric_clean(df[med_col]) if med_col else pd.Series(np.nan, index=df.index)

    out = pd.Series(np.nan, index=df.index, dtype=float)
    if statin_seqns is not None:
        out.loc[:] = 0.0
    out.loc[bpq080 == 2] = 0.0
    out.loc[chol_med == 2] = 0.0
    out.loc[chol_med == 1] = 1.0
    if statin_seqns and "SEQN" in df.columns:
        seqns = pd.to_numeric(df["SEQN"], errors="coerce")
        out.loc[seqns.isin(statin_seqns)] = 1.0
    return out


def harmonize_physical_activity(df: pd.DataFrame, cycle_id: str) -> pd.Series:
    """Map NHANES physical activity questionnaires (1999–2023) to 4 JAKVAS-compatible levels."""
    out = pd.Series(pd.NA, index=df.index, dtype="object")

    if cycle_id in {"1999-2000", "2001-2002", "2003-2004", "2005-2006"}:
        pad200 = _to_numeric_clean(df["PAD200"]) if "PAD200" in df.columns else pd.Series(np.nan, index=df.index)
        pad320 = _to_numeric_clean(df["PAD320"]) if "PAD320" in df.columns else pd.Series(np.nan, index=df.index)
        paq180 = _to_numeric_clean(df["PAQ180"]) if "PAQ180" in df.columns else pd.Series(np.nan, index=df.index)
        answered = pad200.notna() | pad320.notna() | paq180.notna()
        out.loc[answered] = "sedentary"
        out.loc[paq180 == 2] = "low"
        out.loc[(pad320 == 1) | (paq180 == 3)] = "moderate"
        out.loc[(pad200 == 1) | (paq180 == 4)] = "high"
        return out

    if cycle_id == "2021-2023":
        mod_q = _to_numeric_clean(df["PAD790Q"]) if "PAD790Q" in df.columns else pd.Series(np.nan, index=df.index)
        vig_q = _to_numeric_clean(df["PAD810Q"]) if "PAD810Q" in df.columns else pd.Series(np.nan, index=df.index)
        answered = mod_q.notna() | vig_q.notna()
        out.loc[answered] = "sedentary"
        out.loc[(mod_q > 0) & (mod_q < 7777)] = "moderate"
        out.loc[(vig_q > 0) & (vig_q < 7777)] = "high"
        return out

    # 2007-2020 GPAQ (PAQ605/PAQ620/PAQ635/PAQ650/PAQ665)
    cols = {c: _to_numeric_clean(df[c]) if c in df.columns else pd.Series(np.nan, index=df.index) for c in ("PAQ605", "PAQ620", "PAQ635", "PAQ650", "PAQ665")}
    answered = pd.concat(cols.values(), axis=1).notna().any(axis=1)
    out.loc[answered] = "sedentary"
    out.loc[cols["PAQ635"] == 1] = "low"
    out.loc[(cols["PAQ620"] == 1) | (cols["PAQ665"] == 1)] = "moderate"
    out.loc[(cols["PAQ605"] == 1) | (cols["PAQ650"] == 1)] = "high"
    return out


def harmonize_race_ethnicity(df: pd.DataFrame) -> pd.Series:
    """Harmonize RIDRETH3 (2011+, distinguishes Non-Hispanic Asian == 6) and RIDRETH1."""
    if "RIDRETH3" in df.columns:
        mapping3 = {
            1: "mexican_american",
            2: "other_hispanic",
            3: "non_hispanic_white",
            4: "non_hispanic_black",
            6: "non_hispanic_asian",
            7: "other_multiracial",
        }
        return _to_numeric_clean(df["RIDRETH3"]).map(mapping3).fillna("unknown")
    if "RIDRETH1" in df.columns:
        mapping1 = {
            1: "mexican_american",
            2: "other_hispanic",
            3: "non_hispanic_white",
            4: "non_hispanic_black",
            5: "other_multiracial",
        }
        return _to_numeric_clean(df["RIDRETH1"]).map(mapping1).fillna("unknown")
    return pd.Series("unknown", index=df.index, dtype="object")


def compute_egfr_series(df: pd.DataFrame) -> pd.Series:
    """Compute CKD-EPI 2021 race-free eGFR row-wise on valid positive creatinine, age, and sex."""
    egfr = np.full(len(df), np.nan, dtype=float)
    cr_arr = pd.to_numeric(df["creatinine_mg_dl"], errors="coerce").to_numpy(dtype=float)
    age_arr = pd.to_numeric(df["age_years"], errors="coerce").to_numpy(dtype=float)
    sex_arr = df["sex"].to_numpy()
    for i in range(len(df)):
        cr = cr_arr[i]
        age = age_arr[i]
        sex = sex_arr[i]
        if np.isfinite(cr) and cr > 0 and np.isfinite(age) and age > 0 and sex in {"female", "male"}:
            egfr[i] = compute_egfr_ckdepi_2021(
                creatinine_mg_dl=float(cr),
                age_years=int(round(age)),
                sex=sex,
                round_int=False,
            )
    return pd.Series(egfr, index=df.index, dtype=float)
