# Delivery time prediction — recovering the process behind 1,000 deliveries

What makes a food delivery take the time it takes? And how much of the variation
around any prediction can a model actually remove? This repository answers both
questions from a single file: `data/Food_Delivery_Times.csv`. It holds 1,000
delivery records — an order ID, seven features (distance, preparation time,
courier experience, weather, traffic, time of day, vehicle type) and one
integer target, `Delivery_Time_min`. From that file alone, the project recovers
the generating process, fits the model that process dictates, and ships a
prediction service built on exactly what the recovered noise allows.

**The short version.** The delivery clock is a kitchen time, plus a pace over a
distance, plus a few flat penalties for weather and traffic, minus a little for
courier experience. The noise around it is not measurement error. It is a
*random pace*, so the miss grows with distance. And it is **bounded**. That one
reading determines everything downstream: the model, the loss, the ranking
metric, and the shape of the product. The service quotes a **range**, not a
point, and that range is a finite guarantee rather than a confidence level.

One policy runs through the whole pipeline: **nothing is imputed and nothing
exogenous is fitted.** Rows missing a predictive field are dropped, which is
unbiased here because the EDA shows the missingness is ignorable. Incident rows
never enter a fit. A served request that omits a field is answered under a
worst-case assumption rather than a statistical guess, so the quote can only err
early, never late.

On data used for nothing else, the shipped model reaches **R² 0.888 on normal
operations — 99.2% of the ceiling the data's own noise law implies.** Almost
nothing is left to win on accuracy. The remaining value lies elsewhere: in what
gets promised to the customer, and in what happens on the ~3% of deliveries that
go wrong for reasons no feature can predict.

---

## The findings

1. **The noise is a random per-km pace, not additive error.** Residual variance
   is `Var(ε | d) = 1/12 + d²/3`. The `d²/3` comes from a `Uniform(2, 4)` per-km
   pace band, the `1/12` from the file's own integer rounding, and there is no
   other additive term. Both constants are *derived* from the process, not
   fitted ([EDA §3–4](EDA_report.md), figure
   [md_eda_variance_law](reports/figures/md_eda_variance_law.png)). With
   incidents excluded from every fit, the estimator this law dictates wins the
   bake-off outright: plain weighted least squares, `w ∝ 1/(d² + 1/4)`. No
   robust loss is needed, because robustness was only ever standing in for the
   data policy. The weights are what matter — drop them and the same model gives
   up 0.07 min of CV MAE and 18 places. An earlier revision kept incidents in
   training and leaned on a Huber loss instead. A bent mean from exactly those
   rows is what a circular variance estimate once read as a ≈2.6 min² noise
   floor (§4 tells that story).
2. **The error is bounded and roughly uniform, not Gaussian**
   ([EDA §5, §9](EDA_report.md), figure
   [md_eda_interval](reports/figures/md_eda_interval.png)). So the interval is
   the **full range**. A 95% band would presume a tail that does not exist. The
   shipped, calibrated version is `±(0.97·d + 0.5)` min. It covers **99.4%** of
   held-out normal deliveries, with flat coverage from the shortest distance
   quintile to the longest ([model_notes.md](model_notes.md), figure
   [md_interval_coverage](reports/figures/md_interval_coverage.png)). A request
   that omits weather, traffic or experience gets the same band around a
   worst-case estimate. It is wider and errs earlier — never silently less
   reliable.
3. **The tail is detached *and* unpredictable — two separate claims, two
   separate tests** ([EDA §2](EDA_report.md), figures
   [md_eda_incident_detached](reports/figures/md_eda_incident_detached.png) and
   [md_eda_incident_unpredictable](reports/figures/md_eda_incident_unpredictable.png)).
   About 3% of deliveries run ~45 min late. Tested against the shipped model's
   own misses, a classifier with every feature scores **AUC 0.525** (95% CI
   0.394–0.655) against a 0.524 shuffled control
   ([error_insights.md](error_insights.md); the EDA's population-level version
   of the same test reads 0.47 vs 0.50). The right response is an exception
   path, not a better predictor.
4. **A weighted linear model beats gradient boosting here**, and the bake-off
   says why ([model_notes.md](model_notes.md)): the target is near-linear, the
   informative features are few, and *n* is 709. Bagged trees lose worst
   (+1.78 min), because they cannot extrapolate a linear trend.
5. **Two features are provably inert.** `Time_of_Day` and `Vehicle_Type` fail an
   explicit F-test (F = 0.71, *p* = 0.55 and F = 0.75, *p* = 0.47). They were
   tested, not inferred from a low importance score ([EDA §6–7](EDA_report.md),
   figure [md_eda_weights](reports/figures/md_eda_weights.png)).

The method is the transferable part: **recover the noise structure first, and
let it choose the estimator, the loss, and the interval.**

---

## Reproducing it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./reproduce.sh
```

`reproduce.sh` regenerates every number and figure cited in the reports, in
dependency order. Each stage also runs on its own — they are the six
`model_pipeline/*.py` scripts it lists. Everything is seeded and reproducible,
and the held-out test split is touched once, at the end of `final_model.py`.

To serve the shipped model:

```bash
uvicorn api.main:app --reload          # http://127.0.0.1:8000/docs
```

The bake-off needs `lightgbm`, `xgboost` and `catboost` to reproduce the full
48-candidate ranking. Without them it runs the remaining 33, says so loudly, and
refuses to overwrite the committed complete results.

---

## Reading guide

| Read | For |
|---|---|
| **[EDA_report.md](EDA_report.md)** | How the process was recovered from the file alone — every claim with a test and a figure |
| **[model_notes.md](model_notes.md)** | Modelling logic, the 48-candidate bake-off, metric choice, tuning, and the interval |
| **[explainability.md](explainability.md)** | What the model learned: coefficients, permutation importance, SHAP — and where they disagree |
| **[error_insights.md](error_insights.md)** | When and why it fails, and why the tail is unpredictable rather than under-modelled |
| **[strategic_reflections.md](strategic_reflections.md)** | The discussion: five questions a deployment would face, including the GenAI disclosure |
| **[next_steps.md](next_steps.md)** | Where the next block of effort should go |
| **[sql/sql_queries.sql](sql/sql_queries.sql)** · **[sql/sql_insights.md](sql/sql_insights.md)** | SQL analysis — the core queries, plus further questions worth asking |
| **[api/README.md](api/README.md)** | The prediction service |

---

## Layout

```
├── EDA_report.md              the exploration
├── model_notes.md             modelling
├── explainability.md          feature importance
├── error_insights.md          failure analysis
├── strategic_reflections.md   discussion + GenAI disclosure
├── next_steps.md              roadmap
├── reproduce.sh               regenerate every number and figure
│
├── sql/                       queries and further analysis
├── model_pipeline/            the end-to-end pipeline (see its README)
├── api/                       FastAPI prediction service
├── data/                      the 1,000-row dataset as shipped
├── reports/                   generated figures (PNG) and interactive versions (HTML)
└── viz/                       one Plotly theme, used by every figure
```

---

## Scope, limitations, and process

Every conclusion in the analysis reports comes from the 1,000-row file as
shipped. Model selection, grading, and the performance ceiling itself are all
estimated from the data an analyst actually has. The boundaries of what that
file can support are stated explicitly in
[EDA_report.md → Limitations](EDA_report.md#limitations).

GenAI assistance was substantial in writing the code, and is disclosed in
[strategic_reflections.md §3](strategic_reflections.md#3-tooling-and-process).
