import numpy as np
import pandas as pd
import pytest

from admission.config import FEATURES, TARGET
from admission.data import SchemaError, clean, load_training_data, template_frame
from admission.generate import generate


def test_generator_is_reproducible_and_large_enough():
    a, b = generate(), generate()
    pd.testing.assert_frame_equal(a, b)
    assert len(a) >= 2000
    assert set(FEATURES + [TARGET]) <= set(a.columns)
    assert 0.3 < a[TARGET].mean() < 0.7


def test_cleaning_removes_duplicates_and_impossible_values():
    df, report = load_training_data()
    assert report.duplicates_removed > 0
    assert not df.duplicated().any()
    assert df["cgpa"].dropna().between(5, 10).all()
    assert df["english_score"].dropna().between(0, 120).all()
    assert report.out_of_range_by_column["cgpa"] >= 1
    assert report.rows_out == len(df) >= 2000


def test_invalid_categories_and_text_numbers_become_missing():
    raw = template_frame().astype(object)  # as pandas reads a CSV column that contains text
    raw.loc[0, "program"] = "Astrology"
    raw.loc[1, "cgpa"] = "eight"
    raw.loc[2, "university_tier"] = "  Tier 1 "  # whitespace is tolerated
    out, report = clean(raw, require_target=False)
    assert pd.isna(out.loc[0, "program"])
    assert pd.isna(out.loc[1, "cgpa"])
    assert out.loc[2, "university_tier"] == "Tier 1"
    assert report.invalid_category_by_column == {"program": 1}
    assert report.out_of_range_by_column == {"cgpa": 1}


def test_missing_columns_raise_a_clear_error():
    with pytest.raises(SchemaError, match="cgpa"):
        clean(template_frame().drop(columns=["cgpa"]), require_target=False)


def test_rows_without_valid_target_are_dropped():
    raw = template_frame().assign(admitted=[1, np.nan, 7])
    out, report = clean(raw, require_target=True)
    assert len(out) == 1 and report.rows_dropped_missing_target == 2
