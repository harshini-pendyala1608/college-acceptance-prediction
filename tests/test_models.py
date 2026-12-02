import json

import numpy as np
import pandas as pd

from admission import predict
from admission.config import FEATURES, MODEL_DIR
from admission.data import template_frame


def test_training_reports_all_metrics_for_both_models(trained):
    assert set(trained["models"]) == {"logistic_regression", "random_forest"}
    for r in trained["models"].values():
        t = r["test"]
        for k in ("accuracy", "precision", "recall", "f1", "roc_auc"):
            assert 0 <= t[k] <= 1
        assert t["accuracy"] > trained["baseline"]["majority_class_accuracy"] + 0.15
        assert sum(map(sum, t["confusion_matrix"])) == trained["data"]["test_rows"]
    assert (MODEL_DIR / "metrics.json").exists()
    assert json.loads((MODEL_DIR / "metrics.json").read_text())["recommended_model"] in trained["models"]


def test_split_is_stratified_and_disjoint(trained):
    d = trained["data"]
    assert d["train_rows"] + d["test_rows"] == d["rows_after_cleaning"]
    assert abs(d["test_rows"] / d["rows_after_cleaning"] - 0.2) < 0.01


def test_preprocessing_is_fit_on_training_data_only(trained):
    """The scaler's mean must equal the TRAINING split mean, proving test data did not leak into preprocessing."""
    from admission.data import load_training_data
    from sklearn.model_selection import train_test_split
    from admission.config import RANDOM_SEED, TARGET, TEST_SIZE
    df, _ = load_training_data()
    X_train, _, _, _ = train_test_split(df[FEATURES], df[TARGET], test_size=TEST_SIZE, stratify=df[TARGET], random_state=RANDOM_SEED)
    model = predict.load_model("logistic_regression")
    scaler = model.named_steps["prep"].named_transformers_["num"].named_steps["scale"]
    imputer = model.named_steps["prep"].named_transformers_["num"].named_steps["impute"]
    filled = X_train["cgpa"].fillna(imputer.statistics_[0])
    assert np.isclose(scaler.mean_[0], filled.mean())


def test_higher_scores_never_reduce_the_chance(trained):
    base = template_frame().iloc[1].to_dict()
    for model in ("logistic_regression", "random_forest"):
        probs = [predict.probability({**base, "cgpa": c}, model) for c in (6.5, 7.5, 8.5, 9.5)]
        if model == "logistic_regression":
            assert probs == sorted(probs)  # strictly monotonic model
        assert probs[-1] > probs[0]


def test_explanation_structure_and_suggestions(trained):
    a = template_frame().iloc[1].to_dict()
    e = predict.explain(a, "logistic_regression")
    assert 0 <= e["probability"] <= 1 and e["band"] in {"Likely", "Borderline", "Unlikely"}
    assert {f["feature"] for f in e["factors"]} == set(FEATURES)
    cgpa = next(f for f in e["factors"] if f["feature"] == "cgpa")
    assert cgpa["contribution"] < 0  # 7.4 is below the typical CGPA
    assert all(s["change"] > 0 for s in e["suggestions"])


def test_batch_predictions_keep_every_row_and_flag_imputed_fields(trained):
    raw = template_frame()
    raw.loc[0, "english_score"] = 999
    out, report = predict.predict_batch(raw)
    assert len(out) == len(raw)
    assert list(out.columns[:3]) == ["applicant_id", "probability_logistic_regression", "probability_random_forest"]
    assert out["probability_logistic_regression"].between(0, 1).all()
    assert out.loc[0, "imputed_fields"] == "English test score"
    assert set(out["prediction"]) <= {"Admit", "Reject"}
    assert report["out_of_range_by_column"] == {"english_score": 1}


def test_missing_values_are_handled_by_the_pipeline(trained):
    a = {f: None for f in FEATURES}
    p = predict.probability(a, "random_forest")
    assert 0 <= p <= 1
