import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ui  # noqa: E402,F401
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import streamlit as st  # noqa: E402

from admission import predict  # noqa: E402
from admission.config import CATEGORICAL_FEATURES, ID_COLUMN, NUMERIC_FEATURES  # noqa: E402
from admission.data import SchemaError, template_frame  # noqa: E402
from ui import COLOURS, LABELS, ensure_models, friendly, page, synthetic_notice  # noqa: E402

page("Batch predictions")
st.title("Batch predictions from a CSV file")
synthetic_notice()
metrics = ensure_models()

with st.expander("Required file format", expanded=False):
    spec = [{"Column": c, "Type": "number", "Allowed values": f"{lo} to {hi}", "Description": d} for c, ((lo, hi), d) in NUMERIC_FEATURES.items()]
    spec += [{"Column": c, "Type": "text", "Allowed values": ", ".join(v), "Description": d} for c, (v, d) in CATEGORICAL_FEATURES.items()]
    st.dataframe(pd.DataFrame(spec), hide_index=True, width="stretch")
    st.write(f"An optional `{ID_COLUMN}` column is carried through to the results. Extra columns are ignored.")
st.download_button("Download a template CSV", template_frame().to_csv(index=False).encode(), "applicants_template.csv", "text/csv")

upload = st.file_uploader("Upload applicants (CSV, up to 10 MB)", type=["csv"])
if upload is None:
    st.info("Upload a CSV to score many applicants at once. Use the template above as a starting point.")
    st.stop()

try:
    raw = pd.read_csv(upload)
except Exception as exc:  # malformed CSV, wrong encoding, binary file, ...
    st.error(f"Could not read the file as CSV: {exc}")
    st.stop()
if raw.empty:
    st.warning("The file has no rows.")
    st.stop()
if len(raw) > 50_000:
    st.error("Please upload at most 50,000 rows at a time.")
    st.stop()

try:
    results, report = predict.predict_batch(raw)
except SchemaError as exc:
    st.error(f"{exc}. Download the template to see the expected columns.")
    st.stop()

st.subheader("Validation")
v1, v2, v3, v4 = st.columns(4)
v1.metric("Rows uploaded", report["rows_in"])
v2.metric("Duplicates removed", report["duplicates_removed"])
v3.metric("Invalid values", sum(report["out_of_range_by_column"].values()) + sum(report["invalid_category_by_column"].values()))
v4.metric("Rows scored", len(results))
problems = {**{friendly(k): f"{v} out-of-range" for k, v in report["out_of_range_by_column"].items()},
            **{friendly(k): f"{v} unknown label(s)" for k, v in report["invalid_category_by_column"].items()}}
if problems:
    st.warning("Some values were invalid and have been treated as missing (filled in with typical values by the model). "
               "Affected rows are listed in the `imputed_fields` column. " + "; ".join(f"{k}: {v}" for k, v in problems.items()))
else:
    st.success("All values are valid.")

if results.empty:
    st.stop()

st.subheader("Results")
rec = metrics["recommended_model"]
counts = results["outlook"].value_counts().reindex(["Likely", "Borderline", "Unlikely"]).fillna(0).astype(int)
c1, c2 = st.columns([1, 2])
fig = px.bar(x=counts.index, y=counts.values, color=counts.index, labels={"x": "", "y": "Applicants"},
             color_discrete_map={"Likely": COLOURS["admit"], "Borderline": "#e0a43a", "Unlikely": COLOURS["reject"]})
fig.update_layout(showlegend=False, height=300, margin=dict(t=30, b=10), title=f"Outlook ({LABELS[rec]})")
c1.plotly_chart(fig, width="stretch")
c2.dataframe(results, hide_index=True, width="stretch", height=300,
             column_config={f"probability_{n}": st.column_config.ProgressColumn(LABELS[n], min_value=0, max_value=1, format="percent") for n in LABELS})
st.download_button("Download results (CSV)", results.to_csv(index=False).encode(), "admission_predictions.csv", "text/csv", type="primary")
