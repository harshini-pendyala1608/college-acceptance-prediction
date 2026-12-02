"""Paths and settings. Override with environment variables (see .env.example)."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv() -> None:
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


_load_dotenv()

DATA_PATH = Path(os.environ.get("DATA_PATH", ROOT / "data" / "admissions_synthetic.csv"))
MODEL_DIR = Path(os.environ.get("MODEL_DIR", ROOT / "models"))
RANDOM_SEED = int(os.environ.get("RANDOM_SEED", "42"))
TEST_SIZE = float(os.environ.get("TEST_SIZE", "0.2"))

TARGET = "admitted"
ID_COLUMN = "applicant_id"

# Column definitions: name -> (type, allowed range or categories, description)
NUMERIC_FEATURES = {
    "cgpa": ((5.0, 10.0), "Undergraduate CGPA on a 10-point scale"),
    "entrance_percentile": ((0.0, 100.0), "Entrance examination percentile"),
    "english_score": ((40.0, 120.0), "English proficiency test score (TOEFL-style, out of 120; values below 40 are treated as entry errors)"),
    "internships": ((0, 6), "Number of internships completed"),
    "research_papers": ((0, 5), "Number of research papers or publications"),
    "extracurricular_score": ((1, 5), "Strength of extracurricular record (1 to 5)"),
    "sop_rating": ((1.0, 5.0), "Statement of purpose rating by reviewers (1 to 5)"),
    "lor_rating": ((1.0, 5.0), "Letters of recommendation rating (1 to 5)"),
}
CATEGORICAL_FEATURES = {
    "program": (["Computer Science", "Data Science", "Electrical Engineering", "Mechanical Engineering", "Business Analytics"], "Program applied to"),
    "university_tier": (["Tier 1", "Tier 2", "Tier 3"], "Selectivity of the target university (Tier 1 = most selective)"),
    "application_round": (["Early", "Regular", "Late"], "Application round"),
    "scholarship_requested": (["Yes", "No"], "Whether the applicant requested a scholarship"),
}
FEATURES = list(NUMERIC_FEATURES) + list(CATEGORICAL_FEATURES)

FRIENDLY = {
    "cgpa": "CGPA", "entrance_percentile": "Entrance percentile", "english_score": "English test score",
    "internships": "Internships", "research_papers": "Research papers", "extracurricular_score": "Extracurriculars",
    "sop_rating": "Statement of purpose", "lor_rating": "Recommendation letters", "program": "Program",
    "university_tier": "University tier", "application_round": "Application round", "scholarship_requested": "Scholarship requested",
}
