import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ui  # noqa: E402,F401
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from ui import COLOURS, LABELS, ensure_models, friendly, page, synthetic_notice  # noqa: E402

page("Model comparison")
st.title("Model comparison")
synthetic_notice()
m = ensure_models()
models = m["models"]
rec = m["recommended_model"]

st.markdown(
    f"Both models were tuned with **5-fold cross-validation on the {m['data']['train_rows']:,} training rows** and evaluated **once** "
    f"on **{m['data']['test_rows']:,} held-out test rows**. The recommended model (highest test ROC-AUC) is **{LABELS[rec]}**. "
    f"A model that always predicts the majority class would score **{m['baseline']['majority_class_accuracy']:.1%}** accuracy."
)

rows = []
for name, r in models.items():
    t = r["test"]
    rows.append({"Model": LABELS[name], "CV ROC-AUC (train)": r["cv_roc_auc"], "Accuracy": t["accuracy"], "Precision": t["precision"],
                 "Recall": t["recall"], "F1-score": t["f1"], "ROC-AUC": t["roc_auc"],
                 "Best parameters": ", ".join(f"{k}={v}" for k, v in r["best_params"].items())})
table = pd.DataFrame(rows)
st.dataframe(table.style.format({c: "{:.3f}" for c in ["CV ROC-AUC (train)", "Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]})
             .highlight_max(subset=["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"], color="#d8e8f5"),
             hide_index=True, width="stretch")

a, b = st.columns([1.2, 1])
fig = go.Figure()
for name, r in models.items():
    roc = r["test"]["roc_curve"]
    fig.add_trace(go.Scatter(x=roc["fpr"], y=roc["tpr"], mode="lines", name=f"{LABELS[name]} (AUC {r['test']['roc_auc']:.3f})",
                             line=dict(color=COLOURS[name], width=3)))
fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random guess", line=dict(color="#999", dash="dash")))
fig.update_layout(title="ROC curves (test set)", xaxis_title="False positive rate", yaxis_title="True positive rate", height=420, margin=dict(t=50, b=10))
a.plotly_chart(fig, width="stretch")

with b:
    for name, r in models.items():
        cm = r["test"]["confusion_matrix"]
        z = [[cm[0][0], cm[0][1]], [cm[1][0], cm[1][1]]]
        fig = px.imshow(z, text_auto=True, x=["Predicted reject", "Predicted admit"], y=["Actually rejected", "Actually admitted"],
                        color_continuous_scale=["#f3f6f9", COLOURS[name]], aspect="auto")
        fig.update_layout(title=f"{LABELS[name]}: confusion matrix", height=200, margin=dict(t=40, b=0, l=0, r=0), coloraxis_showscale=False)
        st.plotly_chart(fig, width="stretch")

st.subheader("What drives the predictions")
st.write("**Permutation importance** (model-agnostic): how much the test ROC-AUC drops when one attribute is randomly shuffled. Higher means the model relies on it more.")
perm = pd.concat([pd.DataFrame(r["permutation_importance"]).assign(model=LABELS[n]) for n, r in models.items()])
perm["feature"] = perm["feature"].map(friendly)
order = perm.groupby("feature")["mean"].mean().sort_values().index.tolist()
fig = px.bar(perm, x="mean", y="feature", color="model", barmode="group", error_x="std", orientation="h",
             category_orders={"feature": order[::-1]}, color_discrete_map={LABELS[k]: COLOURS[k] for k in models},
             labels={"mean": "Drop in ROC-AUC when shuffled", "feature": "", "model": "Model"})
fig.update_layout(height=480, margin=dict(t=10, b=10))
st.plotly_chart(fig, width="stretch")

c, d = st.columns(2)
lr = pd.DataFrame(models["logistic_regression"]["model_importance"]).head(12)
fig = px.bar(lr.iloc[::-1], x="value", y="feature", orientation="h", color=lr.iloc[::-1]["value"] > 0,
             color_discrete_map={True: COLOURS["admit"], False: COLOURS["reject"]}, labels={"value": "Coefficient (log-odds)", "feature": ""})
fig.update_layout(title="Logistic Regression: largest coefficients", showlegend=False, height=430, margin=dict(t=50, b=10))
c.plotly_chart(fig, width="stretch")
rf = pd.DataFrame(models["random_forest"]["model_importance"]).head(12)
fig = px.bar(rf.iloc[::-1], x="value", y="feature", orientation="h", color_discrete_sequence=[COLOURS["random_forest"]], labels={"value": "Impurity-based importance", "feature": ""})
fig.update_layout(title="Random Forest: impurity importance", height=430, margin=dict(t=50, b=10))
d.plotly_chart(fig, width="stretch")
st.caption("Positive coefficients raise the chance of admission. Numeric attributes are standardised, so coefficients are comparable per standard deviation. Impurity importance can favour attributes with many distinct values, which is why permutation importance is shown first.")
