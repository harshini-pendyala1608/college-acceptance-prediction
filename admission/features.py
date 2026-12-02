"""
Preprocessing used inside every model pipeline. Because imputation, scaling and encoding live
INSIDE the sklearn Pipeline, they are fit on the training split only, so no test-set statistics
leak into training.
"""
from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from admission.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def make_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric, list(NUMERIC_FEATURES)),
        ("cat", categorical, list(CATEGORICAL_FEATURES)),
    ])
