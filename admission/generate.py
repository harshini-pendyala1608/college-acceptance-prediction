"""
Generates the SYNTHETIC admissions dataset used by this project.

    python -m admission.generate            # writes data/admissions_synthetic.csv

No public admissions dataset with 2,000+ records and these attributes could be bundled,
so the records are simulated. They are NOT real applicants or real university decisions.

Generative model (documented so results can be interpreted honestly):
  * Applicant attributes are drawn from correlated distributions (strong students tend to
    have higher CGPA, entrance percentile and English scores together).
  * A latent "merit" score combines the attributes with diminishing returns for very high
    scores, a bonus for research, and penalties for late applications.
  * University tier sets a different admission bar (Tier 1 is hardest).
  * The decision is Bernoulli(sigmoid(merit - bar + noise)), so outcomes are noisy and no
    model can be perfect.
  * Realistic data problems are injected on purpose: ~2% missing values in some columns,
    ~1% exact duplicate rows and a handful of impossible values (data-entry errors), so the
    cleaning step has real work to do.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from admission.config import DATA_PATH, RANDOM_SEED

N_APPLICANTS = 2500


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def generate(n: int = N_APPLICANTS, seed: int = RANDOM_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ability = rng.normal(0, 1, n)  # hidden academic strength driving correlated scores

    cgpa = np.clip(7.6 + 0.85 * ability + rng.normal(0, 0.45, n), 5.0, 10.0).round(2)
    entrance = np.clip(70 + 16 * ability + rng.normal(0, 9, n), 1, 99.99).round(2)
    english = np.clip(np.round(100 + 6 * ability + rng.normal(0, 6, n)), 60, 120)
    research = rng.choice([0, 1, 2, 3], n, p=[0.62, 0.24, 0.10, 0.04]) + (ability > 1.2) * rng.integers(0, 2, n)
    internships = np.clip(rng.poisson(1.0 + 0.3 * (ability > 0), n), 0, 6)
    extracurricular = np.clip(np.round(rng.normal(3, 1, n)), 1, 5).astype(int)
    sop = np.clip(np.round((3.2 + 0.4 * ability + rng.normal(0, 0.7, n)) * 2) / 2, 1, 5)
    lor = np.clip(np.round((3.3 + 0.35 * ability + rng.normal(0, 0.7, n)) * 2) / 2, 1, 5)
    program = rng.choice(["Computer Science", "Data Science", "Electrical Engineering", "Mechanical Engineering", "Business Analytics"], n, p=[0.32, 0.22, 0.16, 0.14, 0.16])
    tier = rng.choice(["Tier 1", "Tier 2", "Tier 3"], n, p=[0.28, 0.42, 0.30])
    round_ = rng.choice(["Early", "Regular", "Late"], n, p=[0.22, 0.60, 0.18])
    scholarship = rng.choice(["Yes", "No"], n, p=[0.35, 0.65])

    merit = (
        1.6 * (cgpa - 7.6)
        + 0.055 * (entrance - 70) - 0.0006 * np.maximum(entrance - 85, 0) ** 2   # diminishing returns at the top
        + 0.04 * (english - 100)
        + 0.45 * np.minimum(research, 3)
        + 0.18 * np.minimum(internships, 3)
        + 0.12 * (extracurricular - 3)
        + 0.35 * (sop - 3.2) + 0.40 * (lor - 3.3)
        + np.select([round_ == "Early", round_ == "Late"], [0.35, -0.6], 0.0)
        + np.where((scholarship == "Yes") & (tier == "Tier 1"), -0.25, 0.0)
        + np.select([program == "Computer Science", program == "Data Science"], [-0.3, -0.15], 0.0)  # more competitive programs
    )
    bar = np.select([tier == "Tier 1", tier == "Tier 2"], [1.3, -0.1], -1.4)
    p_admit = _sigmoid(1.15 * (merit - bar) + rng.normal(0, 0.6, n))
    admitted = (rng.random(n) < p_admit).astype(int)

    df = pd.DataFrame({
        "applicant_id": [f"APP{100000 + i}" for i in range(n)],
        "cgpa": cgpa, "entrance_percentile": entrance, "english_score": english.astype(int),
        "internships": internships, "research_papers": research, "extracurricular_score": extracurricular,
        "sop_rating": sop, "lor_rating": lor, "program": program, "university_tier": tier,
        "application_round": round_, "scholarship_requested": scholarship, "admitted": admitted,
    })

    # --- inject realistic data-quality problems ---
    for col, frac in (("english_score", 0.025), ("lor_rating", 0.02), ("extracurricular_score", 0.015), ("application_round", 0.01)):
        idx = rng.choice(n, int(frac * n), replace=False)
        df[col] = df[col].astype(object)
        df.loc[idx, col] = np.nan
    bad = rng.choice(n, 6, replace=False)
    df.loc[bad[:3], "english_score"] = [990, 1080, 0]     # typos / impossible scores
    df.loc[bad[3:], "cgpa"] = [78.5, 81.0, -1.0]          # percentage entered instead of CGPA, negative value
    dupes = df.sample(int(0.01 * n), random_state=seed)
    df = pd.concat([df, dupes], ignore_index=True).sample(frac=1, random_state=seed).reset_index(drop=True)
    return df


def main() -> None:
    df = generate()
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_PATH, index=False)
    print(f"Wrote {len(df)} rows ({df['admitted'].mean():.1%} admitted) to {DATA_PATH}")


if __name__ == "__main__":
    main()
