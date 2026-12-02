"""Loading, validation and cleaning of admissions data (training data and uploaded CSVs)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from admission.config import CATEGORICAL_FEATURES, DATA_PATH, FEATURES, ID_COLUMN, NUMERIC_FEATURES, TARGET


@dataclass
class QualityReport:
    rows_in: int
    rows_out: int = 0
    duplicates_removed: int = 0
    missing_by_column: dict[str, int] = field(default_factory=dict)
    out_of_range_by_column: dict[str, int] = field(default_factory=dict)
    invalid_category_by_column: dict[str, int] = field(default_factory=dict)
    rows_dropped_missing_target: int = 0
    errors: list[str] = field(default_factory=list)

    def summary(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}


class SchemaError(ValueError):
    """Raised when a file is missing required columns, so it cannot be processed at all."""


def check_columns(df: pd.DataFrame, require_target: bool) -> None:
    required = FEATURES + ([TARGET] if require_target else [])
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise SchemaError(f"Missing required column(s): {', '.join(missing)}")


def clean(df: pd.DataFrame, require_target: bool = True) -> tuple[pd.DataFrame, QualityReport]:
    """
    Returns a cleaned copy plus a report of everything that was changed.
    - exact duplicate rows are removed
    - numbers are coerced; impossible values (outside the documented range) become missing
    - unknown category labels become missing
    - remaining missing feature values are left for the model's imputer (fit on training data only)
    - rows without a valid target are dropped (training data only)
    """
    check_columns(df, require_target)
    report = QualityReport(rows_in=len(df))
    out = df.copy()

    before = len(out)
    out = out.drop_duplicates()
    report.duplicates_removed = before - len(out)

    for col, ((lo, hi), _) in NUMERIC_FEATURES.items():
        values = pd.to_numeric(out[col], errors="coerce")
        bad = values.notna() & ((values < lo) | (values > hi))
        report.out_of_range_by_column[col] = int(bad.sum() + (values.isna() & out[col].notna()).sum())
        out[col] = values.mask(bad)

    for col, (allowed, _) in CATEGORICAL_FEATURES.items():
        values = out[col].astype("string").str.strip()
        bad = values.notna() & ~values.isin(allowed)
        report.invalid_category_by_column[col] = int(bad.sum())
        out[col] = values.mask(bad).astype(object).where(lambda s: s.notna(), np.nan)

    report.missing_by_column = {c: int(out[c].isna().sum()) for c in FEATURES}

    if require_target:
        target = pd.to_numeric(out[TARGET], errors="coerce")
        valid = target.isin([0, 1])
        report.rows_dropped_missing_target = int((~valid).sum())
        out = out[valid].copy()
        out[TARGET] = target[valid].astype(int)

    report.out_of_range_by_column = {k: v for k, v in report.out_of_range_by_column.items() if v}
    report.invalid_category_by_column = {k: v for k, v in report.invalid_category_by_column.items() if v}
    report.missing_by_column = {k: v for k, v in report.missing_by_column.items() if v}
    report.rows_out = len(out)
    return out.reset_index(drop=True), report


def load_training_data(path: Path = DATA_PATH) -> tuple[pd.DataFrame, QualityReport]:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}. Run: python -m admission.generate")
    raw = pd.read_csv(path)
    return clean(raw, require_target=True)


def outlier_summary(df: pd.DataFrame) -> pd.DataFrame:
    """IQR-based outlier counts per numeric column (informational; valid-but-unusual values are kept)."""
    rows = []
    for col in NUMERIC_FEATURES:
        s = df[col].dropna()
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        rows.append({"column": col, "lower_fence": round(lo, 2), "upper_fence": round(hi, 2),
                     "outliers": int(((s < lo) | (s > hi)).sum())})
    return pd.DataFrame(rows)


def template_frame() -> pd.DataFrame:
    """A small example input file for batch predictions."""
    return pd.DataFrame([
        {ID_COLUMN: "NEW001", "cgpa": 9.1, "entrance_percentile": 94.5, "english_score": 112, "internships": 2, "research_papers": 1,
         "extracurricular_score": 4, "sop_rating": 4.5, "lor_rating": 4.0, "program": "Data Science", "university_tier": "Tier 1",
         "application_round": "Early", "scholarship_requested": "No"},
        {ID_COLUMN: "NEW002", "cgpa": 7.4, "entrance_percentile": 68.0, "english_score": 98, "internships": 1, "research_papers": 0,
         "extracurricular_score": 3, "sop_rating": 3.0, "lor_rating": 3.5, "program": "Mechanical Engineering", "university_tier": "Tier 2",
         "application_round": "Regular", "scholarship_requested": "Yes"},
        {ID_COLUMN: "NEW003", "cgpa": 6.6, "entrance_percentile": 52.0, "english_score": 91, "internships": 0, "research_papers": 0,
         "extracurricular_score": 2, "sop_rating": 2.5, "lor_rating": 3.0, "program": "Computer Science", "university_tier": "Tier 3",
         "application_round": "Late", "scholarship_requested": "No"},
    ])
