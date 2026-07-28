# Error insights — when and why the model fails

Reproduce with `python model_pipeline/errors.py`. Every number is read from
`model_pipeline/error_stats.json`. Measurements are on the 180-row held-out
split — the test side of the fixed split, after dropping rows missing a
predictive field, since nothing is imputed anywhere in this pipeline. It was
touched once, using the shipped model `paceweighted_ols_w1/(d2+1/4)`. There is
one exception, flagged where it occurs: the incident-predictability test needs
more positives than 180 rows contain, so it alone runs on all 911 usable rows.

The headline is a single number that should not be quoted on its own:

| | MAE | RMSE |
|---|---:|---:|
| all 180 held-out rows | **6.426** | 10.639 |
| normal operations (175 rows) | **5.301** | 7.222 |

Five rows move the MAE by a full minute. Everything useful about this model's
failures follows from understanding what those five rows are. So the error
budget is split in two, and the two halves are treated differently.

---

## 1. The error budget splits in two

![error fan](reports/figures/md_error_fan.png)

**Normal operations — 97.2% of deliveries.** The miss is the irreducible random
pace the EDA recovered: bounded, roughly symmetric, and growing with distance
because the noise is multiplicative rather than additive
([EDA_report.md §3–5](EDA_report.md#3-the-variance-is-multiplicative--and-distance-is-the-factor-it-multiplies)).
Mean signed error is **+0.36 min**, a slight tendency to over-quote, which is
the harmless direction. There is essentially no headroom left here — the model
sits at 99.2% of the R² ceiling the noise law implies.

**Incidents — 5 rows, 2.8%.** A detached population averaging **45.8 minutes
late**. The line between the two populations is not a hand-picked number. It is
the decision boundary of the EDA's §2 residual mixture, ≈ ±22 min on this file,
computed once in `data.py` and imported by every pipeline stage. These rows
never enter a fit, since the training side drops them along with the rest of the
data policy. But they stay in the held-out evaluation, because reality will
contain them. They are 2.8% of the rows and **20% of all absolute error**.
Averaged into a single MAE they dominate it. Separated out, they are a caveat
about the world rather than a defect in the model.

The red crosses in the figure sit far outside the band by construction. The band
is not failing there. It covers normal deliveries, and it correctly declines to
cover a population nothing can anticipate.

---

## 2. The incidents are unpredictable, and this is a measurement

The tempting response to a 45-minute tail is a two-stage model: classify "will
this be an incident?", then widen the estimate. That approach was tested
directly against the shipped model's own misses, and it cannot work.

The test takes every large miss across the 911 usable rows — 26 of them — as a
binary target, and fits a gradient-boosted classifier on every available
feature, scored by 5-fold cross-validation. Incidents are deliberately *in* this
dataset: the data policy drops them from fits, not from questions about whether
they could have been foreseen. The labels come from **out-of-fold** residuals,
so no row is judged by a model that fit it, and the shuffled control is trained
and scored on the *same* permutation:

| | AUC |
|---|---:|
| all features | **0.525**  (95% CI 0.394 – 0.655) |
| same model, shuffled labels (control) | 0.524 |

**AUC 0.53 is a coin flip.** It is indistinguishable from its own shuffled-label
control, with a confidence interval straddling 0.5. With only 26 positives this
test could not detect a weak signal. But it rules out a usable one, which is the
decision that matters. No combination of distance, prep time, weather, traffic,
experience, time of day or vehicle type anticipates *which* delivery goes wrong.

This is the most consequential finding for the product, because it determines
what an honest response looks like. If the tail were predictable, the answer
would be a classifier and a wider window for high-risk orders. It is not, so the
choices are:

- widen *every* customer's window by 40 minutes to cover a 3% event, which makes
  the estimate useless for the 97% of deliveries that are fine; or
- quote the normal-operations window, state its coverage honestly, and handle
  incidents as an exception path — detection and communication *after* the fact,
  not prediction before it.

The product takes the second option. The model is not under-fitted here. The
information simply is not in the features.

---

## 3. Where the error lives: distance, not conditions

![error by distance](reports/figures/md_error_by_distance.png)

| distance quintile | ≈ km | MAE | bias | band coverage |
|---|---:|---:|---:|---:|
| Q1 | 2.1 | 0.991 | +0.43 | 100% |
| Q2 | 5.7 | 2.329 | +0.43 | 100% |
| Q3 | 10.1 | 5.140 | −0.74 | 97.2% |
| Q4 | 14.1 | 7.172 | +1.13 | 100% |
| Q5 | 18.5 | 10.940 | +0.58 | 100% |

The MAE on the longest trips is **eleven times** that on the shortest. This is
the defining property of the error, and it is not a deficiency. It is what
multiplicative noise looks like. A random pace applied over 19 km necessarily
produces a larger absolute miss than the same pace over 2 km.

It is also why a single accuracy number is the wrong service-level target.
"±6 minutes" is simultaneously far too loose for a 2 km delivery and far too
tight for a 19 km one. The shipped band `±(0.97·d + 0.5)` is the direct
consequence: **coverage stays flat across the whole distance range** — the amber
line — while the quoted window still narrows for short trips. Mean width is 20.7
minutes, and it covers **99.4%** of normal deliveries, or 96.7% of all rows
including incidents.

Q3's 97.2% is one row, not a weak spot. Exactly one normal-operations row in the
whole split falls outside the band, and it misses by 0.006 minutes — under half
a second. Q1, Q2, Q4 and Q5 read 100% because that row happened to land in Q3.

The band is this tight because it is calibrated on clean rows only. An earlier
revision calibrated it on rows that included imputed fields, and both sides
lost. The imputation misfit is a distance-independent error that can be a whole
ten-minute weather penalty, and it inflated the intercept for everyone.
Meanwhile short trips with a missing field *still* fell out of the band, because
a few minutes of quoted width cannot absorb a wrongly guessed snowstorm.
Dropping those rows — and serving omitted fields under a worst-case assumption
instead (§5) — is what lets the envelope read pure pace noise.

The bias column carries one mild warning: the model over-quotes long trips by
about a minute. That is small, and in the safe direction. But if long-distance
volume grows, it is the first thing to re-check.

---

## 4. Conditions are handled, not mishandled

![error by condition](reports/figures/md_error_by_condition.png)

| Weather | n | MAE | bias | | Traffic | n | MAE | bias |
|---|---:|---:|---:|---|---|---:|---:|---:|
| Clear | 85 | 4.49 | −0.22 | | Low | 69 | 5.68 | +0.58 |
| Windy | 16 | 4.97 | −2.18 | | Medium | 68 | 4.64 | +0.59 |
| Rainy | 46 | 6.19 | +0.59 | | High | 38 | 5.80 | −0.45 |
| Foggy | 17 | 5.24 | +1.82 | | | | | |
| Snowy | 11 | 8.39 | +5.38 | | | | | |

No condition is systematically mispredicted in the direction that would matter.
Rain — the canonical worry for a delivery model — shows bias **+0.59 min**. The
model very slightly *over*-quotes in the rain rather than under-quoting it. The
flat minute penalties it carries are apparently the right shape.

Two caveats, stated rather than buried. Snowy shows the highest MAE in the
table, but most of that is distance, not weather: snowy rows average 12.4 km
against 9.1 km for clear ones, and the miss grows with distance by construction.
Its +5.38 min bias sits on **11 rows**, where the 95% interval still contains
zero, and the same category has the largest coefficient in the model. It is a
cell to watch as data accumulates, not a finding. Windy leans the other way,
−2.18 on 16 rows, which is consistent with noise around a correct penalty rather
than a real asymmetry.

---

## 5. What a missing field costs at serving time

Requests will arrive with gaps — about 9% of the file's rows are missing one of
the predictive fields — and the pipeline's answer is deliberate: **nothing is
imputed.** Rows with a missing predictive field never enter a fit or an
evaluation. A served request that omits one is answered under the **worst-case
assumption** for that field: Snowy, High traffic, novice courier. The quote can
then only err in the direction that keeps the promise, so the delivery arrives
no later than quoted. The interval's low edge comes from the best case, so the
range honestly spans everything the unknown allows.

That safety has a price, and it is measured rather than waved at. Forcing each
field to its worst level across the held-out split, against a baseline MAE of
5.301 and bias +0.36:

| field omitted | MAE (normal ops) | mean over-quote |
|---|---:|---:|
| Courier experience | 6.760 | +3.5 min |
| Traffic level | 8.302 | +5.8 min |
| Weather | **9.104** | **+7.4 min** |

**Weather is the field worth paying to collect.** Leaving it unknown costs a
seven-minute over-quote on the average request, because the policy must price in
a snowstorm that usually is not happening. The response says exactly which
fields were assumed (`worst_case_assumed_for`). So the rate at which callers
omit each field — and therefore how much this table matters in production — is
loggable from responses alone.

---

## 6. Summary for Ops

1. **Quote a range, not a number.** `±(0.97·d + 0.5)` minutes covers ~99% of
   normal deliveries at every distance.
2. **Expect ~3% of deliveries to run ~45 minutes late, and expect no warning.**
   This is measured (AUC 0.53, equal to its shuffled control), not assumed.
   Budget for an exception path — proactive notification and recovery — not for
   a better predictor.
3. **Long trips carry most of the error.** Any accuracy SLA should scale with
   distance. A flat one will be met trivially on short trips and missed
   systematically on long ones.
4. **An omitted field costs an over-quote, never a broken promise.** Unknown
   fields are assumed worst-case, priced at +7.4 min (weather), +5.8 (traffic)
   and +3.5 (experience) on the average request. Protect the weather feed first.
5. **Watch snow.** The largest per-delivery penalty in the model, on the
   thinnest evidence. Revisit once there are more than a few dozen snowy rows.
