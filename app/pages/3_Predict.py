import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ui  # noqa: E402,F401
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from admission import predict  # noqa: E402
from admission.config import CATEGORICAL_FEATURES, FEATURES  # noqa: E402
from ui import COLOURS, LABELS, ensure_models, page, synthetic_notice  # noqa: E402

page("Predict")
st.title("Predict admission for an applicant")
synthetic_notice()
metrics = ensure_models()
ref = metrics["reference_profile"]

with st.form("applicant"):
    st.subheader("Applicant profile")
    c1, c2, c3 = st.columns(3)
    with c1:
        cgpa = st.slider("CGPA (out of 10)", 5.0, 10.0, 8.2, 0.05)
        entrance = st.slider("Entrance exam percentile", 0.0, 100.0, 80.0, 0.5)
        english = st.slider("English test score (out of 120)", 60, 120, 104)
        internships = st.number_input("Internships completed", 0, 6, 1)
    with c2:
        research = st.number_input("Research papers", 0, 5, 0)
        extra = st.select_slider("Extracurricular strength", options=[1, 2, 3, 4, 5], value=3)
        sop = st.select_slider("Statement of purpose rating", options=[1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0], value=3.5)
        lor = st.select_slider("Recommendation letters rating", options=[1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0], value=3.5)
    with c3:
        program = st.selectbox("Program", CATEGORICAL_FEATURES["program"][0])
        tier = st.selectbox("Target university tier", CATEGORICAL_FEATURES["university_tier"][0], index=1, help="Tier 1 universities are the most selective.")
        round_ = st.selectbox("Application round", CATEGORICAL_FEATURES["application_round"][0], index=1)
        scholarship = st.radio("Scholarship requested", ["No", "Yes"], horizontal=True)
        model_name = st.radio("Explain with", list(LABELS), format_func=LABELS.get, index=list(LABELS).index(metrics["recommended_model"]))
    submitted = st.form_submit_button("Predict", type="primary", width="stretch")

applicant = {"cgpa": cgpa, "entrance_percentile": entrance, "english_score": english, "internships": int(internships),
             "research_papers": int(research), "extracurricular_score": extra, "sop_rating": sop, "lor_rating": lor,
             "program": program, "university_tier": tier, "application_round": round_, "scholarship_requested": scholarship}

if not submitted and "last" not in st.session_state:
    st.info("Fill in the profile and press **Predict**. Defaults describe a fairly typical applicant.")
    st.stop()
if submitted:
    st.session_state["last"] = (applicant, model_name)
applicant, model_name = st.session_state["last"]

probs = {n: predict.probability(applicant, n) for n in LABELS}
exp = predict.explain(applicant, model_name)

st.subheader("Result")
g = st.columns(2)
for col, (name, p) in zip(g, probs.items()):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=p * 100, number={"suffix": "%", "valueformat": ".0f"},
        title={"text": f"{LABELS[name]}<br><span style='font-size:0.8em;color:#666'>{predict.band(p)}</span>"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": COLOURS[name]},
               "steps": [{"range": [0, 40], "color": "#f6dedd"}, {"range": [40, 70], "color": "#fbf0d9"}, {"range": [70, 100], "color": "#dcefe3"}]},
    ))
    fig.update_layout(height=250, margin=dict(t=70, b=10, l=30, r=30))
    col.plotly_chart(fig, width="stretch")

agree = abs(probs["logistic_regression"] - probs["random_forest"]) < 0.15
st.markdown(
    f"**Outlook: {exp['band']}.** {LABELS[model_name]} estimates a **{exp['probability']:.0%}** chance of admission, compared with "
    f"**{exp['typical_probability']:.0%}** for a typical applicant in the training data. "
    + ("Both models broadly agree." if agree else "The two models disagree noticeably, so treat this estimate with extra caution.")
)

st.subheader("Why: the factors behind this prediction")
f = pd.DataFrame(exp["factors"])
top = f.head(8).iloc[::-1]
fig = px.bar(top, x=top["contribution"] * 100, y="label", orientation="h", color=top["contribution"] > 0,
             color_discrete_map={True: COLOURS["admit"], False: COLOURS["reject"]},
             labels={"x": "Change in admission chance vs a typical applicant (percentage points)", "label": ""})
fig.update_layout(showlegend=False, height=360, margin=dict(t=10, b=10))
st.plotly_chart(fig, width="stretch")
for row in exp["factors"][:5]:
    st.markdown(f"- {row['sentence']}")
with st.expander("How is this calculated?"):
    st.write(
        "For each attribute, the model is re-run with that attribute replaced by the typical value from the training data "
        "(median for numbers, most common value for categories). The change in predicted probability is that attribute's contribution. "
        "Contributions are estimates and do not add up exactly to the total, because attributes interact."
    )

st.subheader("What would improve the chances most")
if exp["suggestions"]:
    st.dataframe(pd.DataFrame(exp["suggestions"]).assign(
        new_probability=lambda d: d["new_probability"].map("{:.0%}".format),
        change=lambda d: d["change"].map(lambda v: f"+{v * 100:.0f} points"),
    ).rename(columns={"action": "Change", "new_probability": "New estimate", "change": "Difference"}), hide_index=True, width="stretch")
else:
    st.write("This profile is already near the top of the range for every attribute the applicant can change.")

result = pd.DataFrame([{**applicant, **{f"probability_{n}": round(p, 4) for n, p in probs.items()}, "outlook": exp["band"]}])
st.download_button("Download this prediction (CSV)", result.to_csv(index=False).encode(), "prediction.csv", "text/csv")
st.caption("This is a demonstration model trained on synthetic data. It must not be used to make real admission decisions.")
