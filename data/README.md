# Dataset: synthetic college admissions

`admissions_synthetic.csv` is **synthetic**. It was simulated by `admission/generate.py` (seed 42) and contains **no real applicants and no real university decisions**. It is meant for demonstrating data analysis and machine learning techniques, and must not be used to make or justify real admission decisions.

**Why synthetic?** No openly licensed admissions dataset with 2,000+ records and these attributes could be redistributed with this repository. Simulation also means the true data-generating process is known and documented, which makes the model results easier to interpret honestly.

| Property | Value |
|---|---|
| Rows in file | 2,525 (2,500 unique applicants + 25 exact duplicates) |
| Admission rate | about 52% |
| Target | `admitted` (1 = admitted, 0 = rejected) |

## Columns

| Column | Type | Range / values | Meaning |
|---|---|---|---|
| `applicant_id` | text | APP100000 to APP102499 | Identifier (not used for modelling) |
| `cgpa` | number | 5.0 to 10.0 | Undergraduate CGPA |
| `entrance_percentile` | number | 0 to 100 | Entrance exam percentile |
| `english_score` | number | 40 to 120 | English proficiency test score (values below 40 are treated as entry errors) |
| `internships` | integer | 0 to 6 | Internships completed |
| `research_papers` | integer | 0 to 5 | Research papers or publications |
| `extracurricular_score` | integer | 1 to 5 | Strength of extracurricular record |
| `sop_rating` | number | 1 to 5 | Statement of purpose rating |
| `lor_rating` | number | 1 to 5 | Recommendation letters rating |
| `program` | category | Computer Science, Data Science, Electrical Engineering, Mechanical Engineering, Business Analytics | Program applied to |
| `university_tier` | category | Tier 1, Tier 2, Tier 3 | Selectivity of the target university |
| `application_round` | category | Early, Regular, Late | Application round |
| `scholarship_requested` | category | Yes, No | Scholarship requested |
| `admitted` | 0/1 | | Outcome |

## How it is generated

1. A hidden "academic ability" variable makes CGPA, entrance percentile, English score, SOP and LOR ratings correlated, as in real applicant pools.
2. A merit score combines the attributes, with:
   - diminishing returns above the 85th entrance percentile
   - a research bonus
   - an early-round bonus and a late-round penalty
   - slightly more competition for Computer Science and Data Science
   - a small penalty for requesting a scholarship at Tier 1
3. Each university tier sets a different bar (Tier 1 is hardest).
4. The outcome is drawn as `Bernoulli(sigmoid(1.15 × (merit − bar) + noise))`, so decisions are noisy and no model can be perfect.

## Data-quality problems injected on purpose

So that the cleaning step does real work:

- **Missing values:** about 2.5% of `english_score`, 2% of `lor_rating`, 1.5% of `extracurricular_score` and 1% of `application_round`.
- **6 impossible values:** English scores of 990, 1080 and 0, and CGPAs of 78.5 and 81 (percentages typed into a CGPA field) and −1.
- **25 exact duplicate rows.**

`sample_batch.csv` contains 8 made-up applicants (including one invalid CGPA, one unknown program and one missing English score) for trying the batch-prediction page.

Regenerate the dataset with:

```bash
python -m admission.generate
```
