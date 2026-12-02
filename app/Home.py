import ui  # noqa: F401  (sets up import path)
import streamlit as st

from ui import LABELS, ensure_models, page, synthetic_notice, training_data

page("Overview")
st.title("College Acceptance Prediction")
st.write(
    "Predict an applicant's probability of admission, understand which factors drive the prediction, "
    "and compare two machine learning models: **Logistic Regression** and **Random Forest**."
)
synthetic_notice()

metrics = ensure_models()
df, quality = training_data()
rec = metrics["recommended_model"]
best = metrics["models"][rec]["test"]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Applicants (after cleaning)", f"{metrics['data']['rows_after_cleaning']:,}")
c2.metric("Admission rate", f"{metrics['data']['admit_rate']:.1%}")
c3.metric(f"Test accuracy ({LABELS[rec]})", f"{best['accuracy']:.1%}", f"{best['accuracy'] - metrics['baseline']['majority_class_accuracy']:+.1%} vs baseline")
c4.metric("Test ROC-AUC", f"{best['roc_auc']:.3f}")

st.subheader("What you can do here")
a, b = st.columns(2)
with a:
    st.markdown(
        "- **Explore data**: data quality report, acceptance rates by university tier, program and round, distributions and correlations.\n"
        "- **Model comparison**: accuracy, precision, recall, F1, ROC-AUC, ROC curves, confusion matrices and feature importance for both models."
    )
with b:
    st.markdown(
        "- **Predict**: enter an applicant's profile, get the probability from both models, the factors behind it and what would most improve it.\n"
        "- **Batch predictions**: upload a CSV of applicants, validate it and download predictions."
    )

st.subheader("How the models were built")
st.markdown(
    f"""
1. **Cleaning**: {quality['duplicates_removed']} duplicate rows removed, {sum(quality['out_of_range_by_column'].values())} impossible values (for example a CGPA of 78.5) set to missing, and
   remaining missing values imputed **inside** the model pipeline.
2. **Split**: stratified {metrics['data']['train_rows']:,} / {metrics['data']['test_rows']:,} train/test split with a fixed seed ({metrics['random_seed']}).
3. **Tuning**: 5-fold cross-validated grid search on the training set only, optimising ROC-AUC.
4. **Evaluation**: each tuned model scored **once** on the untouched test set.
"""
)
st.page_link("pages/3_Predict.py", label="Try a prediction", icon=":material/arrow_forward:")
st.caption(f"Models trained {metrics['trained_at']} in {metrics['duration_seconds']}s. Retrain with: python -m admission.train")
