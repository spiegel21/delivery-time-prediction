# Delivery Time Prediction — a full cycle, done blind

Clean, explore, model, select, ship — using **only the 1,000-row shipped file**.
Every decision, every grade, and the performance ceiling itself is derived from
the data an analyst actually has. Nothing uses outside knowledge of how the file
was produced.

The EDA is the engine: it recovers the process, and the process picks the model.
Every claim there carries a test and a figure — **[EDA_report.md](EDA_report.md)**.
This document is the modelling half, and does not restate the analysis: each
finding appears only as the decision it forced.

```
python model_pipeline/eda_report.py    # the full EDA: 14 figures + every test
python model_pipeline/bakeoff.py       # every candidate, ranked by repeated CV
python model_pipeline/intervals.py     # the interval the error shape dictates
python model_pipeline/final_model.py   # fit, evaluate on held-out test, ship
```

## 1. Cleaning and missingness

120 missing cells — 30 each in `Weather`, `Traffic_Level`, `Time_of_Day` and
`Courier_Experience_yrs`. Nothing else is dirty. Missingness carries no
information (Welch *t*, all *p* ≥ 0.13;
[EDA §1](EDA_report.md#1-cleaning-and-missingness--is-it-safe-to-drop-the-gaps)) —
the MCAR case, where dropping is unbiased and a missing-indicator earns nothing.

**Policy: drop, don't impute.** No fit anywhere sees an imputed value. Rows
missing a *predictive* field (weather, traffic, experience) leave training and
evaluation; rows missing only inert fields stay, since the model never reads
them. A served request that omits a field is answered under a worst-case
assumption, not a statistical guess (§6).

## 2. EDA — reconstructing the process

Full analysis and evidence in [EDA_report.md](EDA_report.md). What it changed:

| finding | consequence for the model |
|---|---|
| The noise is a **random pace**, not an additive error: `Var = 1/12 + d²/3`, derived from the file's rounding and its measured ±1 min/km band, then tested against the hard bound it implies ([EDA §3–5](EDA_report.md#4-the-noise-law--derived-from-the-process-then-tested)) | weight rows by `1/(d² + 1/4)`; rank by MAE, not RMSE |
| The per-km error is **bounded and uniform**, not Gaussian ([EDA §5](EDA_report.md#5-the-error-is-uniform-and-bounded--not-gaussian)) | the interval is a finite range, not a confidence level (§6) |
| Distance ≈ 3 min/km, prep +1 min/min, experience ≈ −1 min/yr saturating at 5 years; weather and traffic are flat minute penalties on an integer ladder — Weather {Windy 3, Rainy 5, Foggy 7, Snowy 10}, Traffic {Medium 5, High 10} — with no distance interaction (joint *F* = 1.10, *p* = 0.36) ([EDA §6–8](EDA_report.md#6-the-systematic-skeleton--every-features-weight-at-a-glance)) | an additive linear design, experience entered as `min(exp, 5)` |
| `Time_of_Day` and `Vehicle_Type` are inert (*F* ≈ 0.7, *p* = 0.55 and 0.47) | dropped |
| The tail is a detached, exogenous 3% ([EDA §2](EDA_report.md#2-the-exogenous-tail--a-detached-unpredictable-3-set-aside)) | kept out of every fit — see §4 |

> **One correction, disclosed rather than buried.** Two earlier readings of the
> noise law — `Var = 0.342·d²`, then a floor of ≈2.6 min² — came from regressing
> the working model's residual variance on `d²`. That is circular: those
> residuals come from a fit weighted by the very quantity being estimated. The
> incidents' distance-independent bias is what manufactured the apparent floor.
> The law is now *derived*, and the pipeline runs it. Both the working model and
> the shipped estimator weight by `1/(d² + 1/4)`, and the pure `1/d²` variant
> stays in the bake-off as a control on the softening constant.

## 3. What the literature says to do

Production ETA systems are **staged, and start with gradient-boosted trees** —
[Swiggy](https://bytes.swiggy.com/how-ml-powers-when-is-my-order-coming-part-ii-eae83575e3a9)
(four models, L1 loss),
[Uber](https://www.uber.com/us/en/blog/deepeta-how-uber-predicts-arrival-times/)
(DeeprETA predicts a *residual* on a routing engine; it replaced XGBoost for
latency, not accuracy —
[arXiv:2206.02127](https://arxiv.org/abs/2206.02127)),
[DoorDash](https://careersatdoordash.com/blog/improving-etas-with-multi-task-models-deep-learning-and-probabilistic-forecasts/),
[Instacart](https://tech.instacart.com/how-instacart-delivers-on-time-using-quantile-regression-2383e2e03edb).
On tabular data generally, [Shwartz-Ziv & Armon
(2022)](https://arxiv.org/abs/2106.03253) found XGBoost beat every deep tabular
model, and [Grinsztajn et al. (2022)](https://arxiv.org/abs/2207.08815) credit
three inductive biases: robustness to uninformative features,
non-rotation-invariance, and fitting irregular targets.

**All three advantages are absent here.** The target is smooth and near-linear,
the informative features are few and known, *n* is 709, and nothing is
latency-bound. Small-*n* work points the same way: RF, NN and SVM need roughly
10× more events per variable to stabilise than a linear model
([van der Ploeg et al. 2014](https://link.springer.com/article/10.1186/1471-2288-14-137)).
GBDT is still the honest default and the right thing to *test*. It is simply not
the favourite here, and the bake-off settles it.

## 4. The tail: detached, and unpredictable

Two facts that sound contradictory, each with its own test
([EDA §2](EDA_report.md#2-the-exogenous-tail--a-detached-unpredictable-3-set-aside)):

- **Detached.** A two-component residual mixture beats one component by ≈470
  BIC, isolating ~3% of rows centred about 46 min late — beyond the hard bound
  of the normal error. A separate population, not a heavy tail.
- **Unpredictable.** Those same rows as a classification target are invisible:
  every feature, gradient-boosted, scores **AUC 0.47** against 0.50 on shuffled
  labels (permutation *p* = 0.62).

So the tail is unpredictable in principle, not under-modelled. The response is to
keep it out of every fit and carry it as a product caveat — not a two-stage
classifier that cannot work, and not a 40-minute-wider window for everyone.

## 5. The bake-off

48 tuned configurations across nine families, scored by **repeated 5×5
cross-validation on the 709 clean training rows** and ranked by **trimmed CV
MAE**. The trim bound is not hand-picked: it is the decision boundary of the §4
mixture (≈ ±21.8 min), computed in `data.py` and imported by every stage.

The grade is a ceiling **estimated from the recovered noise law**, by
`blind_ceiling` on the clean training frame — dirty rows would fake a variance
floor. MAE floor ≈ **4.94 min**, R² ceiling ≈ **0.895**.

![ranking](reports/figures/md_model_ranking.png)

| # | model | family | CV MAE (trim) | ± sd | Δ vs best | CV R² (trim) |
|---:|---|---|---:|---:|---:|---:|
| 1 | gls_huber_p1.0_eps2.0 | linear / GLS | 4.9141 | 0.010 | — | 0.8963 |
| 2 | paceweighted_ols_w1/d² *(control on the constant)* | EDA-derived | 4.9143 | 0.010 | +0.0002 | 0.8963 |
| 3 | **paceweighted_ols_w1/(d²+1/4)** *(shipped)* | **EDA-derived** | **4.9146** | 0.009 | +0.0005 | **0.8963** |
| 6 | paceweighted_huber_w1/(d²+1/4) | EDA-derived, robust | 4.931 | 0.021 | +0.017 | 0.8957 |
| 10 | wquantile_median_invd | weighted quantile | 4.942 | 0.022 | +0.028 | 0.8954 |
| 21–22 | control pair *(same model, specified twice)* | *control* | 4.981 | 0.020 | +0.067 | 0.8947 |
| 23 | svr_rbf_C300 | kernel | 4.986 | 0.023 | +0.072 | 0.8930 |
| 25 | lgbm_lineartree_fair10_mono | LightGBM | 4.994 | 0.019 | +0.080 | 0.8938 |
| 30 | cb_mae_d2 | CatBoost | 5.101 | 0.042 | +0.187 | 0.8833 |
| 33 | xgb_stump_mae | XGBoost | 5.130 | 0.051 | +0.216 | 0.8857 |
| 34 | gbr_mae_stump | sklearn boosted | 5.130 | 0.027 | +0.216 | 0.8865 |
| 47 | extratrees_leaf3_mae | bagged trees | 5.684 | 0.079 | +0.770 | 0.8606 |
| 48 | rf_500_leaf20 | bagged trees | 6.693 | 0.038 | +1.779 | 0.8110 |

- **The top ten are a statistical tie, and all ten are weighted linear models.**
  They fall within 0.03 min, comparable to their fold-to-fold SD. CV cannot
  crown a winner here, and should not pretend to. The shipped model is the one
  the EDA *derives*: on clean data, least squares under inverse-variance weights
  is the Gauss–Markov answer. It sits 0.0005 min from the nominal #1 — twenty
  times smaller than either's fold SD.
- **R² cannot produce this ranking.** The top twenty-nine span 0.890–0.896, and
  the top ten just 0.0011. That is too compressed to separate what MAE
  separates, and it is not even monotone: CatBoost places 30th on MAE while
  scoring below the 33rd and 34th. R² speaks only at the bottom, where the
  random forest gives up **0.085** — fourteen times the span of those
  twenty-nine. Two cautions. The top cluster's 0.8963 sits 0.0013 *above* the
  0.895 ceiling, which is estimation error in the ceiling rather than a model
  beating the noise. And CV R² is not comparable with the test R² below:
  different rows, different denominator.
- **The weights carry the family.** The unweighted control — same design, same
  loss, weight power zero — gives up 0.067 min and eighteen places. Weighting by
  the derived noise law is the one decision separating the top cluster from the
  merely decent. The softening constant, by contrast, is invisible. `1/(d²+1/4)`
  and the pure `1/d²` control differ by 0.0003 min, exactly as the law predicts,
  since the constant bends the weight 20% at 1 km and 0.06% at 20 km. The
  pipeline runs the derived law because it is derived, not because CV can see
  it.
- **Robustness stopped mattering once the incidents left the training data.**
  The Huber twin sits 6th, +0.017 behind. An earlier revision trained on
  incident-laden data needed it badly; that protection now lives in `data.py`,
  visible and testable, instead of implicit in an influence function.
- **Trees lose as predicted.** Boosted: +0.08 to +0.22, and the best LightGBM is
  the `linear_tree` + monotone-constraint one — the configuration told to behave
  linearly. Bagged: +0.77 and +1.78, since a forest averages piecewise constants
  and cannot extrapolate a linear trend. Capacity is not the axis that matters;
  whether the hypothesis class contains the truth is.
- **A replication check, by accident.** Rows 21–22 are the same model entered
  twice independently, as a control and as a baseline. They agree to 0.0001 min.

**On the held-out split**, touched once, the shipped model reaches **R² 0.888 —
99.2% of the estimated ceiling**. Normal-operations MAE is **5.30** against the
4.94 floor, and part of that gap is measurement, since the floor estimate
carries the working model's own estimation error. There is essentially nothing
left on the table.

## 6. Prediction intervals

A point ETA is the wrong product, and the EDA fixes the shape of the right one.
The error is bounded and uniform
([EDA §5](EDA_report.md#5-the-error-is-uniform-and-bounded--not-gaussian)). So
the honest interval is the **full range**, not a confidence level. A "95% CI"
would presume a tail that does not exist.

Three rules, calibrated on training data and scored on the held-out split:

| rule | coverage | mean width | max gap across distance |
|---|---:|---:|---:|
| constant ±k | 0.754 | 17.6 | **0.600** |
| scaled ±q·d | 0.994 | 41.2 | 0.029 |
| **full range ±(0.97·d + 0.9)** | **0.977** | 21.4 | 0.057 |

![interval coverage](reports/figures/md_interval_coverage.png)

The constant rule's respectable average hides its defect — coverage runs 1.00 on
the shortest quintile and 0.40 on the longest. The scaled rule fixes the shape
but, lacking an intercept, must over-widen to cover short trips. The full-range
shape wins on both: distance scaling for the pace, plus an intercept absorbing
the file's rounding and the model's estimation error (not a noise floor — the
EDA finds none).

**The shipped band re-fits that shape on the final model's residuals, landing at
`±(0.97·d + 0.5)` and covering 99.4% of held-out normal deliveries with flat
coverage across every distance quintile** ([error_insights.md](error_insights.md)).
Coefficients move between fits — same shape, re-estimated per model — but every
fit keeps the property that matters: a finite, distance-scaled promise.

It is this tight only because the calibration rows are clean. The band prices
pace noise alone, on rows where every field is known. A request that *omits* a
field is answered worst-case instead — upper edge from the worst levels, lower
edge from the best — so the unknown is spanned, not guessed. Both halves of that
policy are measured in [error_insights.md §5](error_insights.md), including the
price: +7.4 min of over-quote for unknown weather, +5.8 for traffic, +3.5 for
experience.

## 7. What this exercise measured

The model is finished — it reaches the ceiling the data's own noise law implies.
The transferable result is the method: **derive the noise structure first, and
let it choose the estimator.** Two decisions define the winning model: weight by
inverse variance, and fit only the endogenous population. Both come straight
from "the noise is a random pace" and "the tail is a detached process," and from
nothing else.

The same discipline paid off twice more. Under uniform weights the experience
knee looks unidentifiable. But the recovered weights lean on low-noise short
trips, and the knee appears — ≈5 years, ≈−1 min/yr. Second, CV genuinely could
not separate the top ten. So the shipped choice rests on the EDA that derives
it, not on a third decimal place.

## Limits

These findings are about *this dataset*. No coefficient is claimed as a fact
about food delivery at large. And the result that a weighted linear model beats
boosting generalises to **processes shaped like this one** — smooth near-linear
target, few informative features, small *n*, bounded multiplicative noise — not
to delivery data in general. What transfers is the discipline: recover the noise
law first, and let it pick the model, the loss, and the interval.
