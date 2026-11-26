# Is Annual Rainfall Associated with Crop Yield in India?
**Data Science Research Capstone & Whitepaper** - Kiruthiga (B.Tech AI & Data Science, SKCET)
RAB Tech Academy - Data Science with Python and R internship

This repository continues **Task 1 (Research Preregistration)**: same dataset (Kaggle *Crop Yield in Indian States*),
same research question, same adjustment variables and the same pipeline tests. Task 1 preregistered the analysis but did
not analyse the real outcome data; this capstone runs it and adds a predictive-modelling workflow and a formal report.

## Research question
Is annual rainfall associated with crop yield across Indian crops, states and seasons (1997-2020) after adjusting for crop,
state, season and crop year, and does rainfall improve prediction of yield in future years?

| ID | Hypothesis | Decision rule |
|----|-----------|---------------|
| H0 (Task 1) | No adjusted association between annual rainfall and yield | two-sided p >= 0.05 |
| H1 (Task 1) | A non-zero adjusted association exists | reject H0 if two-sided p < 0.05 |
| H2 (capstone) | Non-linear rainfall response | quadratic term < 0, p < 0.05 |
| H3 (capstone) | Rainfall improves out-of-sample prediction | bootstrap 95% CI of hold-out R-squared gain excludes 0 |

## Results summary (real data run)
- Preregistered model (crop yield ~ standardised rainfall + crop, state, season, crop year; State-Year clustered SE, n = 19,435):
  +5.92 t/ha per 1 SD of annual rainfall (about 812 mm), 95% CI 0.57 to 11.26, p = 0.030, so H0 is rejected at alpha = 0.05.
- The result is **not robust**: only 3 of the 7 preregistered/sensitivity specifications reach p < 0.05 (HC3 p = 0.31, State-clustered p = 0.13,
  log-yield p = 0.18) and the effect is about zero after trimming extreme yields. Raw yield is very heavy-tailed (some crops use a different unit scale).
- Rainfall adds less than 0.01% explained variance; crop and state dominate prediction. H2 (non-linearity) and H3 (rainfall improves prediction) are not supported.
- Best on state-grouped CV: ridge regression; best on hold-out years (2015+): random forest (R-squared 0.909, MdAPE 18.3%).
- Full details: `report/Capstone_Research_Report.pdf`.

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# 1. put the real Kaggle file at data/raw/crop_yield.csv
python run_all.py          # cleans data, fits models, writes results/results.json and report/Capstone_Research_Report.pdf
python -m pytest -q        # 9 automated pipeline tests
```
If `data/raw/crop_yield.csv` is missing, the pipeline falls back to a synthetic stand-in with the same
schema and **marks the report as a synthetic demonstration run**. With the real file present the notice
disappears and every number, table and figure is regenerated from the real data.

## Structure
```
data/raw/            original Kaggle CSV (not committed)
data/synthetic/      synthetic stand-in with a known rainfall effect
data/processed/      cleaned dataset written by the pipeline
src/pipeline.py      cleaning, features, OLS inference, CV model selection, hold-out test, figures
src/build_report.py  builds the PDF from results/results.json
notebooks/           narrated notebook for mentor review
tests/               synthetic-data pipeline test
report/              Capstone_Research_Report.pdf and figures
environment/         pinned requirements (lockfile)
```

## Method summary
- Target: log yield. Features: standardised annual rainfall, log fertilizer/ha, log pesticide/ha, log area, year, crop, season, state.
- Preregistered inference: multiple linear regression of crop yield on standardised rainfall, adjusted for crop, state, season, crop year (State-Year clustered SE), with HC3 and other sensitivity analyses.
- Models: crop-mean baseline, ridge, random forest, histogram gradient boosting.
- Validation: 5-fold CV grouped by state on 1997-2014 for selection; hold-out 2015+ for final scores; seed 42.
- Explainability: permutation importance, partial dependence, ablation of rainfall (H3) and of fertilizer/pesticide (exploratory).

## Limitations
Observational data: results are associations, not causal effects. Fertilizer is recorded in total kg, not by nutrient.
