import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ui  # noqa: E402,F401  (adds the project root to the import path)
import plotly.express as px  # noqa: E402
import streamlit as st  # noqa: E402

from admission.config import NUMERIC_FEATURES  # noqa: E402
from admission.data import outlier_summary  # noqa: E402
from ui import COLOURS, friendly, page, synthetic_notice, training_data  # noqa: E402

page("Explore data")
st.title("Explore the data")
synthetic_notice()
df, quality = training_data()
df = df.assign(outcome=df["admitted"].map({1: "Admitted", 0: "Rejected"}))
colour_map = {"Admitted": COLOURS["admit"], "Rejected": COLOURS["reject"]}

st.subheader("Data quality")
q1, q2, q3, q4 = st.columns(4)
q1.metric("Rows in raw file", f"{quality['rows_in']:,}")
q2.metric("Duplicates removed", quality["duplicates_removed"])
q3.metric("Impossible values fixed", sum(quality["out_of_range_by_column"].values()))
q4.metric("Missing values (imputed later)", sum(quality["missing_by_column"].values()))
with st.expander("Details by column"):
    st.write("**Out-of-range values set to missing:**", {friendly(k): v for k, v in quality["out_of_range_by_column"].items()} or "None")
    st.write("**Missing values after cleaning:**", {friendly(k): v for k, v in quality["missing_by_column"].items()} or "None")
    st.write("**Statistical outliers (IQR rule).** These are kept because they are valid, just unusual:")
    st.dataframe(outlier_summary(df).assign(column=lambda d: d["column"].map(friendly)), hide_index=True, width="stretch")

st.subheader("Acceptance rates")
c1, c2, c3 = st.columns(3)
for col, container in (("university_tier", c1), ("program", c2), ("application_round", c3)):
    rates = df.groupby(col)["admitted"].agg(["mean", "count"]).reset_index().sort_values("mean", ascending=False)
    fig = px.bar(rates, x=col, y="mean", text=rates["mean"].map("{:.0%}".format), hover_data={"count": True},
                 labels={col: friendly(col), "mean": "Admission rate"}, color_discrete_sequence=[COLOURS["logistic_regression"]])
    fig.update_layout(yaxis_tickformat=".0%", height=330, margin=dict(t=30, b=10), title=f"By {friendly(col).lower()}")
    container.plotly_chart(fig, width="stretch")

st.subheader("Academic performance by outcome")
a, b = st.columns(2)
for col, container in (("cgpa", a), ("entrance_percentile", b)):
    fig = px.histogram(df, x=col, color="outcome", nbins=35, barmode="overlay", opacity=0.7, color_discrete_map=colour_map,
                       labels={col: friendly(col), "outcome": "Outcome"})
    fig.update_layout(height=340, margin=dict(t=30, b=10), title=f"{friendly(col)} distribution")
    container.plotly_chart(fig, width="stretch")

c, d = st.columns(2)
sample = df.sample(min(1200, len(df)), random_state=1)
fig = px.scatter(sample, x="cgpa", y="entrance_percentile", color="outcome", facet_col="university_tier", opacity=0.6,
                 color_discrete_map=colour_map, category_orders={"university_tier": ["Tier 1", "Tier 2", "Tier 3"]},
                 labels={"cgpa": "CGPA", "entrance_percentile": "Entrance %ile", "outcome": "Outcome"})
fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
fig.update_layout(height=420, margin=dict(t=60, b=10), title="CGPA vs entrance percentile, by university tier")
c.plotly_chart(fig, width="stretch")

corr = df[list(NUMERIC_FEATURES) + ["admitted"]].corr().round(2)
corr.index = corr.columns = [friendly(x) if x != "admitted" else "Admitted" for x in corr.columns]
fig = px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto")
fig.update_traces(textfont_size=11)
fig.update_layout(height=420, margin=dict(t=60, b=10), title="Correlation between numeric attributes and admission")
d.plotly_chart(fig, width="stretch")

st.subheader("Correlation with admission")
target_corr = corr["Admitted"].drop("Admitted").sort_values()
fig = px.bar(target_corr, orientation="h", labels={"value": "Correlation with admission", "index": ""}, color_discrete_sequence=[COLOURS["logistic_regression"]])
fig.update_layout(height=330, showlegend=False, margin=dict(t=10, b=10))
st.plotly_chart(fig, width="stretch")
st.caption("Correlation is not causation. University tier, program and round are categorical and are shown in the acceptance-rate charts above.")

with st.expander("Preview the cleaned dataset"):
    st.dataframe(df.drop(columns="outcome").head(200), hide_index=True, width="stretch")
