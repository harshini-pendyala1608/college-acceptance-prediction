# College Acceptance Prediction

An end-to-end machine learning application that predicts the probability of college admission, explains which factors drive each prediction, and compares **Logistic Regression** with a **Random Forest**.

**Python · Pandas · scikit-learn · Plotly · Streamlit**

![Prediction with explanation](docs/screenshots/04-predict.png)

> **Data notice:** this project uses a **synthetic** dataset of 2,500 simulated applicants ([how it was generated](data/README.md)). It contains no real applicants or university decisions, and the models must not be used for real admission decisions.

---

## Contents

1. [Problem statement and objectives](#problem-statement-and-objectives)
2. [Key features](#key-features)
3. [Technology stack](#technology-stack)
4. [System architecture](#system-architecture)
5. [Dataset](#dataset)
6. [Machine learning methodology](#machine-learning-methodology)
7. [Results](#results)
8. [Explaining predictions](#explaining-predictions)
9. [Screenshots](#screenshots)
10. [Getting started](#getting-started)
11. [Retraining](#retraining)
12. [Running the tests](#running-the-tests)
13. [Deployment](#deployment)
14. [Project background](#project-background)
15. [Future enhancements](#future-enhancements)

---

## Problem statement and objectives

Applicants often have no clear sense of their chances or of which part of their profile matters most. Admissions teams want a quick, consistent first read on large applicant pools. A bare probability helps neither group unless it comes with reasons.

**Objectives**

- Analyse 2,000+ admission records to find the factors that influence outcomes.
- Build and **fairly compare** Logistic Regression and Random Forest classifiers, with proper train/test separation and no data leakage.
- Report honest evaluation metrics: accuracy, precision, recall, F1, ROC-AUC and confusion matrices.
- Give **explained** predictions for individual applicants, plus "what would help" suggestions.
- Support **batch scoring** of uploaded CSV files with validation and downloadable results.

## Key features

| Page | What it does |
|---|---|
| **Overview** | Headline metrics, how the models were built, navigation |
| **Explore data** | Data-quality report (duplicates, impossible values, missing values, IQR outliers), admission rates by tier, program and round, distributions by outcome, CGPA vs entrance scatter by tier, correlation heatmap |
| **Model comparison** | Metrics table with cross-validation and test scores, ROC curves, confusion matrices, permutation importance for both models, Logistic Regression coefficients, Random Forest impurity importance, chosen hyper-parameters |
| **Predict** | Applicant form, gauges for both models, outlook band (Likely, Borderline, Unlikely), factor contribution chart, plain-language reasons, what-if improvements, CSV download |
| **Batch predictions** | Column specification, template download, CSV upload with validation (missing columns, out-of-range numbers, unknown labels, duplicates), results table with flagged imputed fields, outlook summary, CSV download |

Also included:

- a **reproducible training pipeline** (`python -m admission.train`) that saves model artefacts and a `metrics.json` report
- a documented synthetic data generator
- 18 automated tests, including a smoke test of every page
- CI on GitHub Actions

## Technology stack

| Purpose | Tools |
|---|---|
| Data processing | pandas, NumPy |
| Machine learning | scikit-learn (Pipeline, ColumnTransformer, SimpleImputer, StandardScaler, OneHotEncoder, LogisticRegression, RandomForestClassifier, GridSearchCV, StratifiedKFold, permutation_importance) |
| Model storage | joblib |
| Visualisation | Plotly |
| Application | Streamlit (multi-page) |
| Testing and CI | pytest, Streamlit AppTest, GitHub Actions |

## System architecture

```mermaid
flowchart LR
  subgraph Data
    G["admission/generate.py<br/>synthetic data generator"] --> CSV[("data/admissions_synthetic.csv")]
  end
  subgraph Pipeline["Training pipeline (admission/)"]
    CL["data.py<br/>validate + clean"] --> SP["Stratified 80/20 split"]
    SP --> CV["5-fold CV grid search<br/>(training rows only)"]
    CV --> LR["Logistic Regression"]
    CV --> RF["Random Forest"]
    LR & RF --> EV["Evaluate once on test set<br/>+ permutation importance"]
  end
  ART[("models/<br/>*.joblib + metrics.json")]
  subgraph App["Streamlit app (app/)"]
    H["Overview"]
    E["Explore data"]
    M["Model comparison"]
    P["Predict + explanation"]
    B["Batch CSV predictions"]
  end
  CSV --> CL
  EV --> ART
  ART --> M & P & B
  CSV --> E
  P -. "predict.py<br/>occlusion explanations,<br/>what-if suggestions" .- ART
```

Static image: [docs/architecture.png](docs/architecture.png)

```
college-acceptance-prediction/
├── admission/              # reusable package (no UI code)
│   ├── config.py           # paths, column definitions and valid ranges
│   ├── generate.py         # synthetic dataset generator
│   ├── data.py             # validation, cleaning, quality report
│   ├── features.py         # preprocessing (inside the model pipeline)
│   ├── train.py            # tuning, evaluation, artefacts
│   └── predict.py          # loading, predictions, explanations, batch scoring
├── app/                    # Streamlit UI
│   ├── Home.py
│   ├── ui.py               # shared helpers
│   └── pages/              # Explore data, Model comparison, Predict, Batch
├── data/                   # synthetic dataset, sample batch file, dataset docs
├── models/                 # generated artefacts (git-ignored)
├── tests/
└── docs/
```

## Dataset

**2,525 rows** in the raw file: 2,500 unique applicants plus 25 duplicates. Each row has 12 features and a binary target `admitted` (51.6% admitted).

| Type | Features |
|---|---|
| Numeric | CGPA, entrance percentile, English test score, internships, research papers, extracurricular score, SOP rating, LOR rating |
| Categorical | Program, university tier, application round, scholarship requested |

The data is **synthetic**. No openly licensed admissions dataset of this size and shape could be bundled, so the generator simulates correlated applicant attributes, a merit score with realistic effects, a different admission bar per university tier, and random noise. It also deliberately injects **missing values, impossible entries and duplicates** so the cleaning step has real work to do. Full documentation: [data/README.md](data/README.md).

## Machine learning methodology

1. **Validation and cleaning** (`admission/data.py`):
   - Remove exact duplicates (25).
   - Coerce numbers. Values outside documented ranges become missing (6, for example a CGPA of 78.5).
   - Unknown category labels become missing.
   - Rows without a valid target are dropped.
   - Everything is recorded in a quality report shown in the app.
   - IQR outliers that are valid but unusual are reported, not removed.
2. **Split:** stratified 80/20 train/test split (2,000 / 500 rows) with a fixed seed.
3. **Preprocessing inside the pipeline:**
   - numeric features: median imputation and standardisation
   - categorical features: most-frequent imputation and one-hot encoding

   Because these steps are inside the scikit-learn `Pipeline`, they are fit on training folds only. **No test statistics leak into training**, and a test checks this.
4. **Tuning:** `GridSearchCV` with 5-fold stratified cross-validation on the training set, optimising ROC-AUC.
   - Logistic Regression: C ∈ {0.01, 0.1, 1, 10}
   - Random Forest: max_depth ∈ {6, 10, None} × min_samples_leaf ∈ {1, 5, 15}, with 300 trees
5. **Evaluation:** each tuned model is scored **once** on the untouched test set. Metrics: accuracy, precision, recall, F1, ROC-AUC, confusion matrix and ROC curve.
6. **Interpretation:** permutation importance on the test set (model-agnostic), Logistic Regression coefficients and Random Forest impurity importances.
7. **Artefacts:** `models/logistic_regression.joblib`, `models/random_forest.joblib` and `models/metrics.json` (all metrics, parameters, data-quality report, and the typical-applicant reference profile used for explanations).

## Results

Held-out test set: 500 applicants. Majority-class baseline accuracy: **51.6%**.

| Model | CV ROC-AUC (train) | Accuracy | Precision | Recall | F1 | ROC-AUC | Best parameters |
|---|---|---|---|---|---|---|---|
| **Logistic Regression** | 0.934 | **86.8%** | 0.887 | 0.853 | 0.870 | **0.941** | C = 1.0 |
| Random Forest | 0.925 | 85.0% | 0.868 | 0.837 | 0.852 | 0.930 | max_depth = None, min_samples_leaf = 5, 300 trees |

**Interpretation**

- Both models are far above the baseline and close to each other.
- Logistic Regression edges ahead, which is expected: the simulated decision process is close to logistic, so a linear model fits it well and the forest's extra flexibility mostly adds variance.
- On real data with stronger non-linear effects, the ranking could differ. That is why both are evaluated the same way.

**Most influential factors** (permutation importance, both models): CGPA, then entrance percentile, then university tier, followed by application round, recommendation letters and research. Logistic Regression coefficients show that applying to a Tier 1 university and applying late lower the odds most.

These figures come from the included synthetic data with seed 42. Rerunning `python -m admission.train` reproduces them.

## Explaining predictions

For any applicant, `admission/predict.py`:

1. **Predicts** the probability with both models and assigns an outlook band: Likely (70% or more), Borderline (40% to 70%) or Unlikely (below 40%).
2. **Explains** it by occlusion:
   - Each attribute is replaced in turn with the typical value from the training data (median or most common).
   - The model is re-run, and the change in probability is that attribute's contribution, for example *"CGPA of 7.4 lowers the chance by 9 points compared with a typical applicant (7.59)."*
   - This works the same way for both models and is easy to explain.
   - Contributions are estimates and don't add up exactly, because attributes interact.
3. **Suggests improvements** by re-scoring realistic changes one at a time: CGPA +0.3, entrance +5 percentile points, one more internship or paper, a stronger SOP or LOR, applying early. It shows the ones that help most.

## Screenshots

| | |
|---|---|
| **Overview** ![](docs/screenshots/01-overview.png) | **Explore data** ![](docs/screenshots/02-explore-data.png) |
| **Model comparison** ![](docs/screenshots/03-model-comparison.png) | **Prediction and explanation** ![](docs/screenshots/04-predict.png) |
| **Batch predictions with validation** ![](docs/screenshots/05-batch-predictions.png) | |

## Getting started

### Prerequisites

- Python **3.11+**
- Git

No database is needed.

### Setup

```bash
git clone https://github.com/<your-username>/college-acceptance-prediction.git
cd college-acceptance-prediction
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
```

Optional configuration (defaults work out of the box):

```bash
cp .env.example .env    # DATA_PATH, MODEL_DIR, RANDOM_SEED, TEST_SIZE
```

### Train and run

```bash
python -m admission.train          # about 30 seconds; writes models/ and prints the metrics
streamlit run app/Home.py
```

Open **http://localhost:8501**. If you skip the training step, the app trains the models automatically on first launch.

To try batch scoring, upload `data/sample_batch.csv`. It includes an invalid CGPA, an unknown program and a missing English score, so you can see the validation messages.

## Retraining

```bash
python -m admission.generate   # optional: regenerate the synthetic dataset
python -m admission.train      # clean, split, tune, evaluate, save
```

To use your own data, point `DATA_PATH` in `.env` to a CSV with the same columns (see [data/README.md](data/README.md)) and retrain. The cleaning step validates the file and reports any problems.

## Running the tests

```bash
pytest -q
```

Models are trained once into a temporary folder for the test session, so your `models/` folder is not touched.

**18 tests across 3 files:**

| File | Covers |
|---|---|
| `test_data.py` | Generator is reproducible and large enough, duplicates and impossible values removed, unknown labels and text in number columns handled, clear error for missing columns, invalid targets dropped |
| `test_models.py` | All metrics in range and well above baseline for both models, confusion matrix totals, split sizes, **preprocessing fit on training data only (leakage check)**, higher CGPA never lowers the chance, explanation structure and sign, batch scoring keeps every row and flags imputed fields, all-missing input handled |
| `test_app.py` | Every Streamlit page runs without errors (Streamlit AppTest), and submitting the Predict form shows a result |

## Deployment

The app is **not currently deployed**. It is ready for **Streamlit Community Cloud**:

1. Push this repository to GitHub.
2. At share.streamlit.io, create an app from the repository with main file `app/Home.py`.
3. Deploy. `requirements.txt` is installed automatically, and the models are trained on first launch (about 30 seconds) because `models/` is not committed.

## Project background

The original version was a college project at KL University that analysed college admission data with Python and data-visualisation techniques to predict acceptance.

This repository is a **rebuilt and extended portfolio version**, written from scratch. New in this version:

- the documented synthetic dataset with injected data-quality issues
- the cleaning and validation module
- leakage-safe pipelines with cross-validated tuning
- the side-by-side Logistic Regression and Random Forest evaluation
- permutation importance
- per-applicant explanations and what-if suggestions
- the multi-page Streamlit app with batch CSV scoring
- the automated tests and CI

The results above are what this rebuilt version achieves on the synthetic dataset. They are not figures from the original project.

## Future enhancements

- Probability calibration (reliability curve, Platt or isotonic scaling) and threshold tuning per use case
- Gradient boosting (for example HistGradientBoosting or XGBoost) as a third candidate
- SHAP values as an alternative explanation method
- Fairness analysis if real data with group attributes were used
- Model versioning with MLflow

## License

[MIT](LICENSE)
