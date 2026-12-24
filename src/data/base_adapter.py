"""Abstract cohort adapter interface and canonical survival schema definitions."""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import pandas as pd

METADATA_COLUMNS: tuple[str, ...] = (
    "record_id",
    "cohort_source",
    "cycle_id",
    "race_ethnicity",
    "survey_weight",
    "psu",
    "strata",
    "bp_device_type",
)

TIER1_ML_FEATURES: tuple[str, ...] = (
    "age_years",
    "sex",
    "sbp_mmhg",
    "dbp_mmhg",
    "bmi_kg_m2",
    "waist_cm",
    "smoking_status",
    "diabetes_hx",
    "bp_meds",
    "physical_activity",
    "family_hx_early_cvd",
)

TIER2_EXTRA_FEATURES: tuple[str, ...] = (
    "total_chol_mg_dl",
    "hdl_chol_mg_dl",
    "hba1c_pct",
    "egfr_ckdepi2021",
    "statin_use",
    "uacr_mg_g",
)

TIER2_ML_FEATURES: tuple[str, ...] = TIER1_ML_FEATURES + TIER2_EXTRA_FEATURES

OPTIONAL_LAB_FEATURES: tuple[str, ...] = (
    "creatinine_mg_dl",
    "ldl_chol_mg_dl",
    "triglycerides_mg_dl",
    "fpg_mg_dl",
)

SURVIVAL_COLUMNS: tuple[str, ...] = (
    "followup_months",
    "event_code",
    "cvd_subcause",
)

CANONICAL_COLUMNS: tuple[str, ...] = (
    METADATA_COLUMNS
    + TIER1_ML_FEATURES
    + TIER2_EXTRA_FEATURES
    + OPTIONAL_LAB_FEATURES
    + SURVIVAL_COLUMNS
)


def file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file using streaming chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class BaseCohortAdapter(ABC):
    """Pluggable interface for primary-prevention cohort ingestion (NHANES, MESA, ARIC, SATUSEHAT)."""

    @property
    @abstractmethod
    def cohort_name(self) -> str:
        """Return unique identifier for the cohort source."""

    @abstractmethod
    def fetch(self) -> Path:
        """Download or verify raw source files and return the local raw directory path."""

    @abstractmethod
    def load_canonical(self) -> pd.DataFrame:
        """Load, harmonize, filter, and return the canonical primary-prevention DataFrame."""

    @abstractmethod
    def dataset_card(self) -> dict[str, Any]:
        """Return structured provenance, funnel counts, quality audits, and limitation metadata."""
