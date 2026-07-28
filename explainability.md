# Explainability — what the model learned, and how we know

Reproduce with `python model_pipeline/explain.py`. Every number below is read
from `model_pipeline/explain_stats.json`. The model explained here is the
shipped one — `paceweighted_ols_w1/(d2+1/4)` on the `hinge` design, with
experience entered as `min(exp, 5)`. It was fitted on the 709 clean training
rows and is explained on the 180 held-out rows it never saw.

This analysis has a shortcut most ETA write-ups do not: **the shipped model is
linear, so its parameters are already the explanation, in minutes.** Nothing has
to be approximated. That makes this document a *cross-check* rather than a
search for insight. Three methods of increasing machinery are applied, and the
interesting result is where they agree and where they deliberately disagree.

---

## 1. The coefficients are the explanation

![coefficients](reports/figures/md_explain_coefficients.png)

| feature | coefficient | reading |
|---|---:|---|
| Distance | **+3.020** min/km | the pace: three minutes per kilometre |
| Preparation time | **+0.987** min/min | prep enters the clock essentially minute-for-minute |
| Courier experience | **−0.997** min/yr | each year removes about a minute, capped at 5 |
| Weather: Windy | +2.813 | flat penalty vs a Clear baseline |
| Weather: Rainy | +4.856 | |
| Weather: Foggy | +6.842 | |
| Weather: Snowy | +10.210 | |
| Traffic: Medium | +4.966 | flat penalty vs a Low baseline |
| Traffic: High | +9.937 | |

Intercept: 4.74 min.

These land strikingly close to round integers. Weather runs **≈3 / 5 / 7 / 10**,
traffic **≈5 / 10**, prep **≈1**, experience **≈−1**. The model was never told
to prefer round numbers. Nor did the EDA seed them, and it reached the same
ladder by a different route
([EDA_report.md §6–8](EDA_report.md#6-the-systematic-skeleton--every-features-weight-at-a-glance)).
Two independent estimates landing on one integer ladder is strong evidence that
the process really is a sum of flat minute penalties — not something subtler
that we happen to be approximating linearly.

That is the whole explainability story for normal operations: **the ETA is a
pace times a distance, plus the kitchen, plus a small stack of fixed penalties,
minus a little for experience.** An operations manager can compute it by hand.

---

## 2. Permutation importance — and why it ranks things differently

![permutation importance](reports/figures/md_explain_permutation.png)

Each column is shuffled one at a time on the held-out rows, 30 repeats each,
measuring the increase in normal-operations MAE from a 5.301 min baseline:

| feature | ΔMAE when shuffled | coefficient |
|---|---:|---:|
| Distance | **+16.12** ± 0.98 | +3.020 |
| Preparation time | **+4.94** ± 0.50 | +0.987 |
| Traffic: High | +1.88 ± 0.24 | +9.937 |
| Traffic: Medium | +0.90 ± 0.16 | +4.966 |
| Courier experience | +0.68 ± 0.13 | −0.997 |
| Weather: Rainy | +0.63 ± 0.15 | +4.856 |
| Weather: Foggy | +0.47 ± 0.14 | +6.842 |
| Weather: Snowy | **+0.25** ± 0.14 | **+10.210** |
| Weather: Windy | +0.18 ± 0.05 | +2.813 |

> **A methodological note, because it changed these numbers by a factor of
> 2.7.** The normal-operations subset has to be fixed *once*, from the
> unpermuted errors, and every permuted score averaged over those same rows. The
> natural-looking alternative is to re-derive the mask after each shuffle. That
> quietly deletes exactly the rows the shuffle broke. The stronger the feature,
> the more rows disappear — so importance shrinks with feature strength. An
> earlier version of this table did that, and reported distance at +6.05 instead
> of +16.12.

**Snowy has the largest coefficient in the model and nearly the smallest
importance.** That is not a contradiction. It is the distinction that matters
most when reading any importance chart:

> A coefficient is *how much this feature moves one delivery.*
> Importance is *how much this feature moves the error across all deliveries.*

Snow adds ten minutes when it happens, and it happens on 11 of 180 held-out
rows. Distance has a coefficient a third the size, but it ranges over 20 km, so
it moves predictions far more in aggregate. Ranking features by importance and
concluding that snow "doesn't matter" would be exactly backwards. Snow matters
enormously to the deliveries it touches. It is simply rare.

So the two charts answer different questions, and Ops needs both. *Which lever
cuts average delivery time?* → the importance chart: distance, then prep. *What
do we tell the customer when it starts snowing?* → the coefficient: add ten
minutes.

---

## 3. SHAP — per-prediction attribution, and one trap worth naming

![shap](reports/figures/md_explain_shap.png)

SHAP answers the question the other two cannot: *why this particular ETA?* Each
point is one held-out delivery. Its position is the minutes that feature added
or removed, relative to an average delivery.

The shape of each row is informative in itself. Distance produces a broad,
two-sided spread, because it is continuous and can push an estimate far in
either direction. The condition dummies are two-valued — a delivery either pays
the snow penalty or it does not — so those rows form two tight clusters rather
than a gradient.

**The verification, and the trap.** For a linear model, SHAP has an exact closed
form: `coef_j · (x_j − E[x_j])`. So the explainer's output can be checked rather
than trusted. On the first run it disagreed by **1.12 minutes**. The cause was
not the model. `shap`'s masker silently subsamples the background set to 100
rows by default, and the background set is what defines `E[x]` — the zero point
every attribution is measured from. A shifted baseline shifts every attribution.
Passing the full training split as the background brings agreement to
**0.00e+00**, exact to floating point.

This is worth stating plainly, because it is the ordinary way SHAP misleads in
production. It does not error. It does not warn loudly. It quietly answers a
slightly different question, and the resulting numbers look entirely plausible.
The check is now an assertion in `explain.py` rather than a one-off. Any
explainability figure that cannot be reconciled against something independently
computed should be treated as decoration.

---

## 4. What none of these explain

Every method above explains the *systematic* part of the model, and that part is
nearly complete. On normal operations the model reaches 99.2% of the R² ceiling
the data's own noise law implies
([model_notes.md §5](model_notes.md#5-the-bake-off)).

None of them explains the ~3% of deliveries that arrive tens of minutes late,
because **there is nothing there to explain**. Those rows are not a region of
feature space the model handles badly. No feature anticipates them at all —
AUC 0.53 against a 0.52 shuffled control
([error_insights.md](error_insights.md)). An importance chart cannot show the
absence of a signal. That is precisely why the failure analysis is a separate
document with a separate test.

The honest summary: **the model is fully interpretable where it is accurate, and
where it is inaccurate there is nothing to interpret.**
