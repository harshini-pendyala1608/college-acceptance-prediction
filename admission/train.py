"""
Reproducible training pipeline.

    python -m admission.train

Steps
  1. Load and clean the dataset (see admission/data.py), recording a quality report.
  2. Stratified train/test split (80/20, fixed seed). The test set is used ONCE, at the end.
  3. For Logistic Regression and Random Forest: tune hyper-parameters with 5-fold
     stratified cross-validation on the training set only (scoring: ROC-AUC).
  4. Evaluate both tuned models on the held-out test set: accuracy, precision, recall,
     F1, ROC-AUC, confusion matrix and ROC curve.
  5. Permutation importance on the test set (model-agnostic) plus model-specific
     coefficients / impurity importances.
  6. Save models/<name>.joblib and models/metrics.json.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from admission.config import FEATURES, MODEL_DIR, RANDOM_SEED, TARGET, TEST_SIZE
from admission.data import load_training_data
from admission.features import make_preprocessor

MODELS = {
    "logistic_regression": {
        "label": "Logistic Regression",
        "estimator": LogisticRegression(max_iter=5000),
        "grid": {"clf__C": [0.01, 0.1, 1.0, 10.0]},
    },
    "random_forest": {
        "label": "Random Forest",
        "estimator": RandomForestClassifier(random_state=RANDOM_SEED, n_jobs=-1),
        "grid": {"clf__n_estimators": [300], "clf__max_depth": [6, 10, None], "clf__min_samples_leaf": [1, 5, 15]},
    },
}


def _evaluate(model, X_test, y_test) -> dict:
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    fpr, tpr, _ = roc_curve(y_test, proba)
    keep = np.unique(np.linspace(0, len(fpr) - 1, min(len(fpr), 120)).astype(int))  # thin the curve for storage
    return {
        "accuracy": round(float(accuracy_score(y_test, pred)), 4),
        "precision": round(float(precision_score(y_test, pred)), 4),
        "recall": round(float(recall_score(y_test, pred)), 4),
        "f1": round(float(f1_score(y_test, pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),  # [[TN, FP], [FN, TP]]
        "roc_curve": {"fpr": fpr[keep].round(4).tolist(), "tpr": tpr[keep].round(4).tolist()},
    }


def _model_specific_importance(name: str, model: Pipeline) -> list[dict]:
    names = model.named_steps["prep"].get_feature_names_out()
    clean = [n.split("__", 1)[1] for n in names]
    if name == "logistic_regression":
        coefs = model.named_steps["clf"].coef_[0]
        order = np.argsort(-np.abs(coefs))
        return [{"feature": clean[i], "value": round(float(coefs[i]), 4)} for i in order]
    imps = model.named_steps["clf"].feature_importances_
    order = np.argsort(-imps)
    return [{"feature": clean[i], "value": round(float(imps[i]), 4)} for i in order]


def run(verbose: bool = True) -> dict:
    started = time.perf_counter()
    df, quality = load_training_data()
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_SEED)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, spec in MODELS.items():
        pipe = Pipeline([("prep", make_preprocessor()), ("clf", spec["estimator"])])
        search = GridSearchCV(pipe, spec["grid"], scoring="roc_auc", cv=cv, n_jobs=-1)
        search.fit(X_train, y_train)
        model = search.best_estimator_
        perm = permutation_importance(model, X_test, y_test, scoring="roc_auc", n_repeats=10, random_state=RANDOM_SEED, n_jobs=-1)
        perm_rows = sorted(
            ({"feature": f, "mean": round(float(m), 4), "std": round(float(s), 4)} for f, m, s in zip(FEATURES, perm.importances_mean, perm.importances_std)),
            key=lambda r: -r["mean"],
        )
        results[name] = {
            "label": spec["label"],
            "best_params": {k.replace("clf__", ""): v for k, v in search.best_params_.items()},
            "cv_roc_auc": round(float(search.best_score_), 4),
            "test": _evaluate(model, X_test, y_test),
            "permutation_importance": perm_rows,
            "model_importance": _model_specific_importance(name, model),
        }
        joblib.dump(model, MODEL_DIR / f"{name}.joblib")

    recommended = max(results, key=lambda n: results[n]["test"]["roc_auc"])
    baseline = {
        "majority_class_accuracy": round(float(max(y_test.mean(), 1 - y_test.mean())), 4),
        "admit_rate_train": round(float(y_train.mean()), 4),
    }
    # Reference profile for explanations: medians / modes of the TRAINING split only.
    reference = {c: (float(X_train[c].median()) if X_train[c].dtype.kind in "if" else str(X_train[c].mode().iloc[0])) for c in FEATURES}

    metrics = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "random_seed": RANDOM_SEED,
        "data": {"rows_after_cleaning": int(len(df)), "train_rows": int(len(X_train)), "test_rows": int(len(X_test)),
                 "admit_rate": round(float(y.mean()), 4), "quality": quality.summary()},
        "baseline": baseline,
        "models": results,
        "recommended_model": recommended,
        "reference_profile": reference,
        "duration_seconds": round(time.perf_counter() - started, 2),
    }
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.DataFrame({**X_test.reset_index(drop=True).to_dict("list"), TARGET: y_test.to_numpy()}).to_csv(MODEL_DIR / "test_set.csv", index=False)

    if verbose:
        print(f"Data: {len(df)} rows after cleaning ({quality.duplicates_removed} duplicates removed); train {len(X_train)}, test {len(X_test)}")
        for n, r in results.items():
            t = r["test"]
            print(f"{r['label']:<20} CV ROC-AUC {r['cv_roc_auc']:.3f} | test acc {t['accuracy']:.3f}  prec {t['precision']:.3f}  rec {t['recall']:.3f}  F1 {t['f1']:.3f}  ROC-AUC {t['roc_auc']:.3f}  {r['best_params']}")
        print(f"Majority-class baseline accuracy: {baseline['majority_class_accuracy']:.3f}. Recommended model: {results[recommended]['label']}")
        print(f"Saved to {MODEL_DIR} in {metrics['duration_seconds']}s")
    return metrics


if __name__ == "__main__":
    run()
