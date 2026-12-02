"""Loading trained models, single and batch predictions, and plain-language explanations."""
from __future__ import annotations

import json
from functools import lru_cache

import joblib
import pandas as pd

from admission.config import CATEGORICAL_FEATURES, FEATURES, FRIENDLY, ID_COLUMN, MODEL_DIR, NUMERIC_FEATURES
from admission.data import clean

MODEL_NAMES = ("logistic_regression", "random_forest")


class ModelsMissing(RuntimeError):
    pass


@lru_cache(maxsize=1)
def load_metrics() -> dict:
    path = MODEL_DIR / "metrics.json"
    if not path.exists():
        raise ModelsMissing("No trained models found. Run: python -m admission.train")
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=2)
def load_model(name: str):
    path = MODEL_DIR / f"{name}.joblib"
    if not path.exists():
        raise ModelsMissing("No trained models found. Run: python -m admission.train")
    return joblib.load(path)


def clear_cache() -> None:
    load_metrics.cache_clear()
    load_model.cache_clear()


def band(p: float) -> str:
    if p >= 0.7:
        return "Likely"
    if p >= 0.4:
        return "Borderline"
    return "Unlikely"


def _frame(applicant: dict) -> pd.DataFrame:
    return pd.DataFrame([{f: applicant.get(f) for f in FEATURES}])


def probability(applicant: dict, model_name: str) -> float:
    return float(load_model(model_name).predict_proba(_frame(applicant))[0, 1])


def explain(applicant: dict, model_name: str) -> dict:
    """
    Occlusion-style explanation that works for both models:
    for each feature, replace the applicant's value with the typical (training median / mode)
    value and measure how much the predicted probability changes. A positive contribution
    means this attribute raised the chance compared with a typical applicant.
    """
    metrics = load_metrics()
    reference = metrics["reference_profile"]
    model = load_model(model_name)
    base = _frame(applicant)
    p = float(model.predict_proba(base)[0, 1])
    p_typical = float(model.predict_proba(_frame(reference))[0, 1])

    variants = []
    for f in FEATURES:
        v = base.copy()
        v[f] = reference[f]
        variants.append(v)
    probs = model.predict_proba(pd.concat(variants, ignore_index=True))[:, 1]

    factors = []
    for f, p_without in zip(FEATURES, probs):
        delta = p - float(p_without)
        val, ref = applicant.get(f), reference[f]
        factors.append({
            "feature": f, "label": FRIENDLY[f], "value": val, "typical": ref, "contribution": round(delta, 4),
            "sentence": _sentence(f, val, ref, delta),
        })
    factors.sort(key=lambda r: -abs(r["contribution"]))
    return {"model": model_name, "probability": round(p, 4), "band": band(p), "typical_probability": round(p_typical, 4),
            "factors": factors, "suggestions": what_if(applicant, model_name, p)}


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def _sentence(f: str, val, ref, delta: float) -> str:
    pts = abs(delta) * 100
    if pts < 0.5:
        return f"{FRIENDLY[f]} ({_fmt(val)}) has little effect on this prediction."
    direction = "raises" if delta > 0 else "lowers"
    points = f"{pts:.0f} point{'' if round(pts) == 1 else 's'}"
    if f in CATEGORICAL_FEATURES:
        compare = f"compared with {_fmt(ref)}" if str(val) != str(ref) else "relative to other values"
        return f"{FRIENDLY[f]}: {_fmt(val)} {direction} the chance by {points} {compare}."
    return f"{FRIENDLY[f]} of {_fmt(val)} {direction} the chance by {points} compared with a typical applicant ({_fmt(ref)})."


IMPROVEMENTS = {
    "cgpa": (0.3, "Raise CGPA by 0.3"),
    "entrance_percentile": (5.0, "Score 5 percentile points higher in the entrance exam"),
    "english_score": (5, "Score 5 points higher in the English test"),
    "internships": (1, "Complete one more internship"),
    "research_papers": (1, "Publish one research paper"),
    "sop_rating": (0.5, "Strengthen the statement of purpose (+0.5 rating)"),
    "lor_rating": (0.5, "Get stronger recommendation letters (+0.5 rating)"),
}


def what_if(applicant: dict, model_name: str, p: float | None = None) -> list[dict]:
    """Estimated effect of realistic, controllable improvements (one at a time)."""
    model = load_model(model_name)
    p = p if p is not None else probability(applicant, model_name)
    rows, labels = [], []
    for f, (step, label) in IMPROVEMENTS.items():
        cur = applicant.get(f)
        if cur is None or pd.isna(cur):
            continue
        hi = NUMERIC_FEATURES[f][0][1]
        new = min(float(cur) + step, hi)
        if new == float(cur):
            continue
        rows.append({**applicant, f: new})
        labels.append(label)
    if applicant.get("application_round") != "Early":
        rows.append({**applicant, "application_round": "Early"})
        labels.append("Apply in the early round")
    if not rows:
        return []
    probs = model.predict_proba(pd.DataFrame(rows)[FEATURES])[:, 1]
    out = [{"action": lbl, "new_probability": round(float(q), 4), "change": round(float(q - p), 4)} for lbl, q in zip(labels, probs)]
    return sorted([o for o in out if o["change"] > 0.005], key=lambda o: -o["change"])[:4]


def predict_batch(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Validates and scores an uploaded file. Invalid values become missing and are imputed by
    the model; the output flags which fields were imputed so the user can fix them.
    """
    cleaned, report = clean(raw, require_target=False)
    if cleaned.empty:
        return cleaned, report.summary()
    metrics = load_metrics()
    out = pd.DataFrame()
    out[ID_COLUMN] = cleaned[ID_COLUMN] if ID_COLUMN in cleaned else [f"row_{i + 1}" for i in range(len(cleaned))]
    X = cleaned[FEATURES]
    for name in MODEL_NAMES:
        out[f"probability_{name}"] = load_model(name).predict_proba(X)[:, 1].round(4)
    rec = metrics["recommended_model"]
    out["prediction"] = (out[f"probability_{rec}"] >= 0.5).map({True: "Admit", False: "Reject"})
    out["outlook"] = out[f"probability_{rec}"].map(band)
    out["imputed_fields"] = X.isna().apply(lambda r: ", ".join(FRIENDLY[c] for c, m in r.items() if m), axis=1)
    out = pd.concat([cleaned[FEATURES].reset_index(drop=True), out.reset_index(drop=True)], axis=1)
    result_cols = [c for c in out.columns if c not in FEATURES and c != ID_COLUMN]
    cols = [ID_COLUMN] + result_cols + FEATURES  # results first, then the (cleaned) inputs
    return out[cols], report.summary()
