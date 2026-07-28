# `model_pipeline/` — the end-to-end pipeline

Data in, shipped model out. The modelling narrative lives in
[model_notes.md](../model_notes.md); this file is the map of the code.

## Order of operations

```bash
python model_pipeline/eda_report.py    # recover the process   -> EDA_report.md + 14 figures
python model_pipeline/bakeoff.py       # rank 48 candidates    -> bakeoff_results.csv, ceiling.json
python model_pipeline/intervals.py     # choose the interval   -> interval_results.csv
python model_pipeline/final_model.py   # fit, score, calibrate -> final_model.pkl, final_report.json
python model_pipeline/explain.py       # explainability        -> explain_stats.json + 3 figures
python model_pipeline/errors.py        # failure analysis      -> error_stats.json + 3 figures
```

Each script is runnable on its own and prints its own findings. Only
`final_model.py` writes the shipped artifact.

## Modules

| file | role |
|---|---|
| `data.py` | Loading, the data policy (`usable()`: rows missing a predictive field are dropped, never imputed; the training side of the fixed split additionally drops incidents), `blind_ceiling()` — the best MAE/R² any model can reach, *estimated from the data's own recovered noise law* rather than looked up — and `TRIM`, the incident threshold, derived as the decision boundary of the EDA §2 residual mixture (≈ ±21.8 min) rather than hand-picked. |
| `features.py` | `Featurizer`: four competing feature designs, each a hypothesis the bake-off can reject. Nothing is imputed — a missing predictive value raises rather than being silently filled, because the silent fallback would score the row as the *best* case. |
| `candidates/` | Nine families of tuned candidates (linear/GLS, robust & quantile, EDA-derived, kernel, LightGBM, XGBoost, CatBoost, sklearn trees, a design sweep), each exposing a `CANDIDATES` dict. |
| `bakeoff.py` | Scores every candidate by repeated 5×5 CV, refitting the featurizer inside each fold so imputation cannot leak. Ranks by trimmed MAE. |
| `intervals.py` | Calibrates and scores three interval rules on held-out data; establishes that the bounded full-range band wins. |
| `final_model.py` | Fits the winner, evaluates once on the test split, calibrates the shipped band on held-back rows, and persists everything. |
| `explain.py` | Coefficients, permutation importance, and SHAP — with SHAP checked against the exact linear closed form. |
| `errors.py` | The error budget, the incident-predictability test, and the cost of a missing field at serving time. |
| `serve.py` | The inference entry point. Loads the artifact and returns point + interval. The only module the API imports. |

## Design decisions worth knowing

**Everything is derived from the shipped file.** Model selection, grading, and
the performance ceiling are all estimated from the 1,000 rows an analyst
actually has.

**Nothing is imputed, anywhere.** Rows missing a predictive field (weather,
traffic, experience) are dropped — the EDA finds the missingness MCAR, so
dropping is unbiased and costs only sample size — and incident rows are
dropped from every fit, so neither population shapes a coefficient. At serving
time a request may still omit those fields: the estimate then assumes the
worst case for them (the quote can only err early, never late) rather than
guessing a typical value.

**Training and serving share one artifact.** `final_model.pkl` carries the
estimator, the fitted featurizer, and the interval constants together.
`serve.py` recomputes none of them, so there is no second implementation of the
feature logic to drift.

**A partial bake-off cannot overwrite a complete one.** The boosting families
need optional dependencies. If they are missing, `bakeoff.py` writes
`bakeoff_results_partial.csv`, prints a loud warning, and leaves the committed
results alone — a 33-candidate ranking otherwise looks exactly like the real
48-candidate one.

## Outputs

Committed alongside the code, because the reports quote them:

- `bakeoff_results.csv` — all 48 candidates, CV and test scores
- `ceiling.json` — the estimated MAE floor and R² ceiling
- `interval_results.csv` — coverage, width and distance-gap for the three rules
- `final_report.json` — the shipped model's held-out evaluation
- `explain_stats.json`, `error_stats.json` — every number quoted in the
  explainability and error reports

`final_model.pkl` is gitignored and rebuilt by `final_model.py`.
