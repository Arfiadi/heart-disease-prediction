"""Jakarta Cardiovascular Risk Score (JAKVAS) — verbatim Kusmana, Med J Indones 2002 Table 5.

Verified risk categories (Kusmana 2002, pp. 230 & 237):
- Low (<10%): -7 to 1
- Moderate (10-20%): 2 to 4
- High (>20%): >=5 (5 to 18)

Note: Explicitly guards against the secondary-literature typo '-7 to -1' that drops scores 0 and 1.
"""

from __future__ import annotations

from src.core.constants import AGE_JAKVAS_DERIVATION_RANGE
from src.core.schemas import BaselineRiskEstimate, ClinicalWarning, Tier1PatientInput

JAKVAS_CITATION = (
    "Kusmana D. The influence of smoking cessation, regular physical exercise and/or "
    "physical activity on survival: a 13 years cohort study of the Indonesian population "
    "in Jakarta (MONICA Jakarta / JAKVAS). Med J Indones 2002;11(4):230-241, Table 5"
)


def _age_points(age_years: int) -> int:
    if 25 <= age_years <= 34:
        return -4
    if 35 <= age_years <= 39:
        return -3
    if 40 <= age_years <= 44:
        return -2
    if 45 <= age_years <= 49:
        return 0
    if 50 <= age_years <= 54:
        return 1
    if 55 <= age_years <= 59:
        return 2
    if 60 <= age_years <= 64:
        return 3
    raise ValueError(f"Age {age_years} outside JAKVAS derivation range 25-64")


def _bp_points_jnc_vi(sbp_mmhg: float, dbp_mmhg: float) -> int:
    """Assign JNC-VI blood pressure points using the higher grade of SBP or DBP."""
    if sbp_mmhg >= 180.0 or dbp_mmhg >= 110.0:
        return 4
    if sbp_mmhg >= 160.0 or dbp_mmhg >= 100.0:
        return 3
    if sbp_mmhg >= 140.0 or dbp_mmhg >= 90.0:
        return 2
    if sbp_mmhg >= 130.0 or dbp_mmhg >= 85.0:
        return 1
    return 0


def _bmi_points(bmi_kg_m2: float) -> int:
    if bmi_kg_m2 >= 30.0:
        return 2
    if bmi_kg_m2 >= 26.0:
        return 1
    return 0


def _smoking_points(smoking_status: str) -> int:
    mapping = {"never": 0, "former": 3, "current": 4}
    return mapping[smoking_status]


def _activity_points(physical_activity: str) -> int:
    mapping = {"sedentary": 2, "low": 1, "moderate": 0, "high": -3}
    return mapping[physical_activity]


def classify_jakvas_score(score: int) -> str:
    """Classify JAKVAS integer score (-7..+18) into Kusmana 2002 risk categories."""
    if score <= 1:
        return "low"
    if score <= 4:
        return "moderate"
    return "high"


def calculate_jakvas(patient: Tier1PatientInput) -> BaselineRiskEstimate:
    """Compute verbatim JAKVAS score for primary prevention adults aged 25–64 (CDSS 30–64)."""
    min_age, max_age = AGE_JAKVAS_DERIVATION_RANGE
    if not (min_age <= patient.age_years <= max_age):
        return BaselineRiskEstimate(
            engine="JAKVAS",
            variant="nonlab",
            region="Indonesia (MONICA Jakarta)",
            horizon_years=10,
            outcome="total_cvd_score",
            risk_pct=None,
            risk_category=None,
            score_raw=None,
            applicable=False,
            in_calibration_range=False,
            citation=JAKVAS_CITATION,
            notes=[
                f"Usia {patient.age_years} tahun di luar usia derivasi JAKVAS ({min_age}–{max_age} tahun); "
                "skor tidak diekstrapolasi diam-diam."
            ],
            warnings=[
                ClinicalWarning(
                    severity="warning",
                    code="OUT_OF_DERIVATION_AGE",
                    message=(
                        f"JAKVAS diturunkan pada usia {min_age}–{max_age} tahun; "
                        f"usia {patient.age_years} tahun berada di luar rentang derivasi."
                    ),
                    field="age_years",
                )
            ],
        )

    pts_sex = 1 if patient.sex == "male" else 0
    pts_age = _age_points(patient.age_years)
    pts_bp = _bp_points_jnc_vi(patient.sbp_mmhg, patient.dbp_mmhg)
    pts_bmi = _bmi_points(patient.bmi_kg_m2)
    pts_smk = _smoking_points(patient.smoking_status)
    pts_dm = 2 if patient.diabetes_hx else 0
    pts_act = _activity_points(patient.physical_activity)

    score = pts_sex + pts_age + pts_bp + pts_bmi + pts_smk + pts_dm + pts_act
    category = classify_jakvas_score(score)
    range_desc = {"low": "<10%", "moderate": "10–20%", "high": ">20%"}[category]

    return BaselineRiskEstimate(
        engine="JAKVAS",
        variant="nonlab",
        region="Indonesia (MONICA Jakarta)",
        horizon_years=10,
        outcome="total_cvd_score",
        risk_pct=None,
        risk_category=category,
        score_raw=float(score),
        applicable=True,
        in_calibration_range=True,
        citation=JAKVAS_CITATION,
        notes=[
            f"Skor JAKVAS {score} (rentang -7 s.d. +18): kategori {category} ({range_desc}).",
            (
                f"Rincian poin — Sex: {pts_sex:+d}, Usia: {pts_age:+d}, TD(JNC-VI): {pts_bp:+d}, "
                f"IMT: {pts_bmi:+d}, Rokok: {pts_smk:+d}, DM: {pts_dm:+d}, Aktivitas: {pts_act:+d}."
            ),
        ],
    )
