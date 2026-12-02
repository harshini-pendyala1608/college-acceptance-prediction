"""Shared Streamlit helpers: path setup, cached loading, model availability, common styling."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from admission import predict  # noqa: E402
from admission.config import FRIENDLY, MODEL_DIR  # noqa: E402
from admission.data import load_training_data  # noqa: E402

COLOURS = {"logistic_regression": "#2c5f8a", "random_forest": "#d9822b", "admit": "#2e8b57", "reject": "#c0504d"}
LABELS = {"logistic_regression": "Logistic Regression", "random_forest": "Random Forest"}


def page(title: str, icon: str = ":mortar_board:") -> None:
    st.set_page_config(page_title=f"{title} | Admission Predictor", page_icon=icon, layout="wide")
    st.markdown(
        """<style>
        .block-container {padding-top: 2rem; max-width: 1200px;}
        div[data-testid="stMetric"] {background: #ffffff; border: 1px solid #dde4ec; border-radius: 10px; padding: 0.8rem 1rem;}
        </style>""",
        unsafe_allow_html=True,
    )


def synthetic_notice() -> None:
    st.caption("All applicant records in this app are synthetic (simulated), not real university admission data. See data/README.md.")


def ensure_models() -> dict:
    """Loads metrics; trains the models on first run if they are missing."""
    try:
        return predict.load_metrics()
    except predict.ModelsMissing:
        with st.spinner("Training the models for the first time (about 30 seconds)..."):
            from admission.train import run
            run(verbose=False)
            predict.clear_cache()
        return predict.load_metrics()


@st.cache_data(show_spinner=False)
def training_data() -> tuple[pd.DataFrame, dict]:
    df, report = load_training_data()
    return df, report.summary()


def friendly(col: str) -> str:
    return FRIENDLY.get(col, col.replace("_", " ").capitalize())


def model_dir() -> Path:
    return MODEL_DIR
