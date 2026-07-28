# EDA — recovering the process from the file alone

## Abstract

A file of 1,000 food deliveries — one integer-valued target, seven features —
is analysed with a single aim: recover the process that generated it, using
nothing outside the file.

The analysis finds a compact additive structure. A base of ≈4.6 min, a pace of
≈3 min/km, preparation time entering minute-for-minute, about −1 min per year of
courier experience saturating at five years, and flat integer-ladder penalties
for weather and traffic. Time-of-day and vehicle type show no detectable effect.

The error is dominated by a bounded random per-km pace, uniform on ±1 min/km. So
residual variance is `1/12 + d²/3`: the `d²` term comes from that band, the
`1/12` from the file's own integer rounding, and there is no other additive
noise. A detached 3% of deliveries arrives 30–60 min late and is unpredictable
from every feature, so it is set aside as exogenous.

These findings, not modelling taste, dictate what follows: inverse-variance
weighting by 1/(d² + 1/4), a robust loss ranked on MAE, a distance-scaled
full-range interval rather than a Gaussian CI, and an accuracy ceiling
(MAE ≈ 5.0 min, R² ≈ 0.89) implied by the data itself.

## Motivation

The reason to look closely at this data is its spread. The 10th–90th band of
delivery time is 25 minutes wide on the shortest trips and 41 minutes on the
longest (§3). For a product that quotes an arrival time, that spread *is* the
problem.

Whether it can be narrowed depends entirely on what it is made of. Variation
that follows from observable structure can be modelled away. Irreducible noise
can only be promised around honestly.

So the question here is not "which model fits best." It is **how much of the
variation is structure, how much is noise, and what shape the noise has.** That
shape decides the estimator, the loss, and the promise a customer can be given.
Everything downstream follows from getting it right.

## Approach

The analysis works out what generates the data rather than describing it,
using only the 1,000 shipped rows — no external truth, no privileged knowledge
of how the numbers were produced. The report builds the delivery-time process
piece by piece; by the end (§10) a reader should be able to write the
recovered model down — every weight and every rule — on a single card. That is
the test the report sets itself: not a gallery of plots, but a reconstruction
you could hand to someone else. Every claim below is backed by a statistical
test and a figure rather than asserted.

Reproduce everything with `python model_pipeline/eda_report.py`. The numbers quoted
below are printed by that script; the figures are written to `reports/figures/`
(static) and `reports/interactive/` (hover/zoom).

**On the resampling.** Every interval and band below is nonparametric: **10,000**
row-bootstrap resamples for the joint-fit coefficients (§6) and the per-level
condition bands (§7), **4,000** for the hinge (§8), and **200** label
permutations for the incident-predictability null (§2). These are Monte-Carlo
budgets, not statistical ones. They do not narrow an interval: the sampling
error of 860 clean rows is the floor, and no amount of resampling reduces it.

What they buy is that the *reported* number stops carrying avoidable noise of
its own. A percentile read off B resamples wobbles as `1/√B`. At 1,000, the last
printed digit of a CI edge still moved between seeds, and a band edge on a
sparse level came out visibly ragged — Snowy has 84 complete rows, an effective
n ≈ 10 under the §4 weights. At 10,000 that jitter is ~3× smaller and sits well
below the printed precision.

The §2 permutation test gains something sharper than smoothness. With only 30
shuffles the finest p-value expressible was 1/31 ≈ 0.03, so the null could be
drawn but not *quantified*. 200 shuffles turn it into a stated p.

**The flow.** §1 cleans the data. §2 isolates an exogenous 3% tail and sets it
aside, so everything after describes the clean process. §3–5 establish the noise
mechanism (why we weight by `1/(d² + 1/4)` and what the error's *shape* is). §6–8 read
off the systematic part — every feature's weight, then the two effects subtle
enough to need their own proof (conditions don't interact with distance;
experience saturates). §9 turns the noise shape into an interval. §10 is the
model card.

---

## 0. The data at a glance

1,000 rows, an order identifier, one target (`Delivery_Time_min`), and seven
features: three numeric
(`Distance_km`, `Preparation_Time_min`, `Courier_Experience_yrs`) and four
categorical (`Weather`, `Traffic_Level`, `Time_of_Day`, `Vehicle_Type`). The
target is integer-valued — a clue that it has been rounded, which matters for the
interval in §9. 120 cells are missing, all in four columns; the analysis below
uses the **883 rows with no missing values** (see §1).

![univariate numeric](reports/figures/md_eda_uni_numeric.png)

![univariate categorical](reports/figures/md_eda_uni_categorical.png)

---

## 1. Cleaning and missingness — is it safe to drop the gaps?

**Decision:** complete-case analysis — drop the ~12% of rows with any missing
value; no imputation anywhere in the EDA.

**Test:** for each column with gaps, a Welch t-test on delivery time for the
rows where it is missing vs present. Every one is far from significant:

| column | missing | t-test on target |
|---|---:|---:|
| `Weather` | 30 | p = 0.55 |
| `Traffic_Level` | 30 | p = 0.25 |
| `Time_of_Day` | 30 | p = 0.13 |
| `Courier_Experience_yrs` | 30 | p = 0.93 |

![missingness](reports/figures/md_eda_missingness.png)

Missingness carries no information about the target, which is consistent with
missing-completely-at-random. One caveat: with only 30 missing cells per column
these tests are low-powered. So this is a failure to find dependence rather than
proof of its absence, and the Limitations section carries that.

Under MCAR, **dropping the incomplete rows is unbiased** — 117 of 1,000,
leaving 883. It also keeps imputed values out of every structural estimate
below, since no median or mode fill ever enters a fit. A missing-indicator
feature would only pay if missingness carried signal about the target, and these
tests do not detect any.

---

## 2. The exogenous tail — a detached, unpredictable 3%, set aside

**Do this first.** Before fitting any structure, identify and remove the
outlier population, so every finding below describes the *normal* generating
process rather than a blend of it with rare shocks. This section resolves an
apparent contradiction — the tail is both a **separate population** and
**impossible to predict** — which needs two figures. Every subsequent section is
handed this label and excludes these ~23 rows from its fit.

### Detached — a second population beyond an empty valley

**Test:** a two-component Gaussian mixture on the residuals of a quick working
model (`time ~ distance + prep + experience + weather + traffic`) vs one
component.

```
GMM BIC:  1-component 6589   vs   2-component 6119   (Δ ≈ 470, decisive)
modes at −0.3 and +45.9 min;  the late mode holds 2.6% of rows
```

![detached population](reports/figures/md_eda_incident_detached.png)

The residuals split into two clumps with an **empty valley** between them.
Normal operations sit inside a hard bound of about ±20 min. The detached cluster
— ~3% of rows, centred ~46 min late — lies past a gap that **no delivery ever
occupies**: no residual falls between about 18 and 29 min, a ~10-min
no-man's-land. The ordinary error is bounded (§4–5), so residuals across that
valley cannot be ordinary variation. A heavy tail thins out continuously. This
one is *detached*. You can identify these rows **after the fact**, from their
residual.

### Unpredictable — nothing anticipates *which* delivery

**Test:** take those same rows as a classification target and try to predict them
from the features; compare against the same model on shuffled labels.

```
gradient-boosted classifier, all features, 5-fold CV:
   AUC  0.47   vs shuffled  0.50 ± 0.07  over 200 label permutations
                                          → permutation p = 0.62, no better than chance
```

![unpredictable](reports/figures/md_eda_incident_unpredictable.png)

No feature carries any signal about which delivery becomes an incident. The real
AUC sits *inside* the shuffled null rather than beyond it — 62% of permutations
score at least as well — so this is not a marginal signal but none at all.
**Detached as a population, invisible as a prediction.** The two facts are consistent: the
delay is real and large (so you see it in the residual afterwards) but exogenous
(so no feature sees it coming). The correct modelling response is therefore a
robust loss that refuses to chase these rows — not a two-stage classifier that
cannot work, and not a wider interval for every customer. **We set them aside now
and fit the rest of the analysis on the clean population.**

---

## 3. The variance is multiplicative — and distance is the factor it multiplies

**Claim:** the spread around the systematic part is not a fixed ± added to every
trip; it is **proportional to distance**, because the randomness sits *on the
distance term itself* — a per-delivery pace.

**Test + figure** — clean rows only: complete cases (§1) with the §2 incidents
held out. Run the same computation on the raw file and a spurious
distance-independent floor appears. That is the dirty rows talking — imputed
values and +30–60 min shocks — not the process. Two views of the same fact:

- The 10th–90th band of the *raw target* widens from **25 min** on the shortest
  trips to **41 min** on the longest. A constant-variance (additive) error would
  give a band of fixed width. The band does not close at the origin, but only
  because modelled predictors — preparation time above all — add their own
  distance-independent spread to the raw target.
- Remove the additive structure (prep, weather, traffic, experience) and bin the
  **standard deviation of the residual**. It now grows as **SD ≈ 0.58 · d**:
  near-proportional to distance, and very nearly through the origin. Very
  nearly, not exactly — §4 adds the file's own ±0.5 min rounding, worth 1/12
  min² and invisible to this one-parameter `SD = k·d` fit. That changes only the
  precise form, not the finding here: the noise is multiplicative in distance.

![variance is multiplicative](reports/figures/md_eda_target_distance.png)

A spread proportional to distance is the signature of a **random coefficient on
distance**. The marginal slope of delivery time on distance is **≈ 3 min/km**,
and that coefficient is the *pace*. Write the process as `time = … + pace·d + …`
and the whole picture snaps into place. Each delivery draws its own pace around
3 min/km — the fit says 2.98 — and the "noise" is nothing but that draw
interacting with distance:

```
ε  ≈  (pace − 3) · d
```

The reader should leave this section with one picture: **the noise lives in the
pace number**. Distance's coefficient is 3 min/km on average. Its fluctuation,
multiplied by the kilometres driven, *is* the error. And distance is the only
feature the error scales with — §7 tests the categoricals formally and finds
them purely additive.

This is the first load-bearing finding, and it has two consequences. Ordinary
least squares is inefficient here, because it lets long, noisy trips dominate.
So **every fit below weights rows by the inverse of their variance**, which is
`1/(d² + 1/4)` once §4 has pinned the law down. It also forecloses a
constant-width interval.

---

## 4. The noise law — derived from the process, then tested

**Claim:** the residual variance is `Var(ε | d) = 1/12 + d²/3`. Both terms are
*derived* from facts the analysis has already established, not fitted to
residuals — and the process they come from makes a hard prediction that the file
either satisfies or does not.

**The derivation.** Two facts read off the file, and one identity:

```
pace    §5 measures the per-km band as Uniform(−1, 1)  ->  Var = (2·1)²/12 = 1/3
round   §0 observes the target is integer-valued       ->  Uniform(−0.5, 0.5), Var = 1/12

        independent, so they add:   Var(ε | d) = 1/12 + d²/3
```

**Why not just fit it instead.** The obvious method — bin residuals by distance,
regress each bin's variance on `d²`, read the intercept — is circular here, and
no amount of iterating fixes it. The residuals come from a fit whose weight *is*
the quantity being estimated, so the loop runs the wrong way: a softer weight
makes the estimator care less about short trips → it predicts them worse → the
measured short-range variance rises → the weight softens further.

Run on this file, it returns a "floor" of **+0.56 min²**, seven times the
rounding term. That number is stable to reseeding and to leverage correction —
yet it moves with the weight used to fit. **A circular estimate can be perfectly
reproducible and still be measuring the estimator rather than the process.**

**The test.** Write the process out with its exact constants — base 4.5, pace 3,
prep 1, experience −1 capped at 5, weather {0,3,5,7,10}, traffic {0,5,10} — and
the residual is `r = (pace − 3)·d + rounding`. Because `|pace − 3| ≤ 1`:

```
|r|  ≤  d + 0.5        on every normal row — no free parameter left to absorb a miss
```

![variance law](reports/figures/md_eda_variance_law.png)

It holds on **860 of 883 rows**, and **all 23 exceptions are exactly the §2
incidents** — the same rows the mixture model isolated, found here by a
completely independent route. The normal rows' residual variance regresses to
**`+0.122 ± 0.042 + 0.321·d²`**, covering the derived `1/12` and `1/3`; whitened
by the derived law, those residuals have SD 0.88–1.03 in *every* distance bin,
with 1.5% of rows outside `±√3`.

**There is no additive noise floor beyond rounding.** An earlier version of this
section reported one — ≈2.6 min², read as a fixed per-delivery overhead. It was
the circular estimate above. The process has a bounded multiplicative pace and
nothing else.

**What this buys:**

1. **The weight** — inverse variance,
   `w(d) = 1/(1/12 + d²/3) ∝ 1/(d² + 1/4)`. The `1/4` is `(1/12)/(1/3)`, derived
   rather than tuned: a soft floor at 0.5 km, below the shortest trip in the file
   (0.59 km). Every structural fit in §6–8 uses it; §4.1 walks the derivation.
2. **The ceiling** — `MAE floor ≈ 5.01 min`, `R² ceiling ≈ 0.892`, the noise law
   against the target's total variance. The model is later graded against *these*
   numbers.

**One estimator change goes with it.** The working model whose residuals drive
§2–§5 is fit by **Huber** regression, not least squares. It cannot exclude the
incidents — its residuals are what §2 uses to *find* them — and least squares is
not robust, so 23 rows at +29 to +62 min drag every coefficient by ~1 minute.
That drag is distance-independent, so it lands in every residual as a near-fixed
offset: most of a short trip's error budget (the process allows SD 0.65 min at
1 km) and nothing at all at 20 km. Left in, it is precisely what reads as an
additive floor. Robustifying the *mean* removes it; no choice of weight can.


### 4.1 From the uniform pace to the weight — the derivation

§4 states the weight; this subsection derives it in three steps, one per panel.

![from the uniform band and the rounding term to the weight](reports/figures/md_eda_weight_derivation.png)

**Step 1 — the variance of the pace draw.** *(left)* A uniform distribution's
variance is fixed by its width alone, and for a band symmetric about zero it
collapses to one number:

```
Var(Uniform(α, β))   =  (β − α)² / 12
Var(Uniform(−a, a))  =  a² / 3
```

§3 wrote the per-trip error as `ε ≈ (pace − 3)·d`: one random pace per delivery,
centred on the ≈3 min/km marginal slope, multiplied by the kilometres driven.
§5 pins that draw's *shape* — `(pace − 3)` is `Uniform(−1, 1)`, i.e. pace on the
band `[2, 4] min/km`. So `a = 1`, `Var(pace − 3) = 1/3` and `SD = 1/√3 ≈ 0.577`.
These are algebraic identities, not fits, and the measured per-km SD is 0.577.
It matches exactly.

The same `(β − α)²/12` fixes the other term. The file's integer rounding is
`Uniform(−0.5, 0.5)`, variance `1/12 ≈ 0.083 min²`. That is the *whole* additive
part of the law.

**Step 2 — propagating it through distance.** *(middle)* A longer trip is a
longer bet on the pace. The same ±1 min/km band is paid out on *every* kilometre
driven, so the arrival's spread widens with distance. Multiplying a random
variable by a constant multiplies its variance by that constant squared. Within
one delivery `d` is fixed, and the rounding is independent of the pace draw, so
the two variances add:

```
Var(ε | d)  =  d² · Var(pace − 3)  +  Var(round)  =  d²/3 + 1/12
```

Beyond a kilometre or so the rounding term is invisible and this is `d/√3` for
all practical purposes. It matters only at the very short end — which is exactly
where the weight is largest.

**Step 3 — the efficient weight.** *(right)* The errors are independent across
deliveries, but their variances grow with distance. The generalized least
squares result — Aitken's theorem, the heteroscedastic extension of
Gauss–Markov — says the minimum-variance unbiased linear estimator weights each
row by the inverse of its error variance:

```
w(d)  =  1 / Var(ε | d)  =  1 / (1/12 + d²/3)  ∝  1 / (d² + 1/4)
```

Only the *ratio* `(1/12)/(1/3) = 1/4` survives. The overall noise level is common
to every row, so it factors out of the weighted normal equations and cancels.
The weight therefore needs no estimate of the noise scale, and has nothing to
tune. It barely bends `1/d²` at all — the two differ by 20% at 1 km and by 0.06%
at 20 km. `noise_weights()` is exactly this, rescaled to mean 1, so the
weighting sets only *relative* influence.

**What the weight is, concretely.** Weighting by the inverse variance is the same
operation as dividing each row by its own standard deviation. Two trips make the
scale legible:

| trip | error SD `√(1/12 + d²/3)` | row divided by | weight `w ∝ 1/(d² + 1/4)` |
|---|---:|---:|---:|
| 2 km | 1.19 min | 1.19 | 0.235 |
| 20 km | 11.55 min | 11.55 | 0.0025 |

The row is *scaled* by `1/SD` — a factor of **9.7** between these two trips — and
the weight, which lives in variance units, is that factor squared: **94**. Two
views of one ratio, not two claims about influence.

**Are the short trips inside the bound now?** Two questions hide in that one.
**Is the law right?** Yes, at every distance, and settling it needs no fitted
model: whitened by `√(1/12 + d²/3)`, residuals against the *exact* recovered
constants have SD **0.88–1.03 in every distance bin** and put 1.5% of rows
outside `±√3`. **Do a *fitted* model's residuals honour it?** Mostly. From 1.5 km
up the whitened SD runs 0.95–1.03 with 2.4–9.8% breaching. Below 1.5 km — 50 rows
— the whitened SD is ≈1.5 and 22% fall outside. That is **not** the noise law
failing; it is the *mean* model being imprecise where the process leaves almost
no room. At 1 km the process permits a total error of only ±1.5 min, and eleven
constants estimated from 883 rows cannot be pinned that finely. The script prints
both whitenings side by side, and the shortest bin is where they part: **22%
outside against the fitted constants, 6.0% against the exact ones, on the same 50
rows**. The gap between "the law is right" and "my fitted residuals honour it" is
estimation error, and on this file it is irreducible.

That chain — uniform band → `1/3` per km → `Var = 1/12 + d²/3` → weight
`1/(d² + 1/4)` — sets the estimator the rest of the report runs on. It is behind
the working-model residuals in §2–5, every structural fit in §6–8, the bootstrap
bands in §7, and the interval in §9.


---

## 5. The error is uniform and bounded — not Gaussian

**Claim:** the per-km error is `Uniform(−1, 1)`, i.e. each delivery draws a pace
on a bounded band. This is the single most consequential finding in the report,
and §4 turns it into a hard bound the file is then tested against.

**Test:** divide the residual by distance and look at its shape as the distance
cut rises. One nuisance needs naming first. The shipped target is integer-valued
(§0), and dividing that ±0.5 min rounding by a small distance turns it into a
large per-km term. So at short range it blurs the shape, and the pace's own
shape emerges only once distance is large enough for the rounding share to
shrink.

A methods note before the table. The per-km residual is re-centred on its sample
median before testing, so the KS location is estimated from the data and the
quoted p-values are approximate. The Normal comparison uses the sample mean and
SD, and is conservative for the same reason.

| subset | n | excess kurtosis | fitted support | KS vs Uniform(−1,1) | KS vs Normal |
|---|---:|---:|---:|---:|---:|
| d ≥ 3 | 737 | −1.13 | ±1.05 | p = 0.72 | p < 0.01 |
| d ≥ 8 | 515 | **−1.18** | **±1.02** | p = 0.91 | p < 0.01 |
| d ≥ 12 | 346 | −1.16 | ±1.01 | p = 0.52 | p = 0.07 |

![per-km error is uniform](reports/figures/md_eda_perkm_uniform.png)

The distribution is flat-topped, with **excess kurtosis −1.18** — a Gaussian is
0, a uniform is −1.2. Its empirical support, the 99th percentile of the absolute
per-km residual, converges towards **±1.0** as the cut rises and the short-range
blur shrinks. The KS null fixes the scale at `Uniform(−1, 1)`, re-centring only
the location, per the note above. Uniformity is never rejected at any cut
(p = 0.52–0.91), while the Normal keeps being rejected wherever the data has
resolution.

Failure to reject is not confirmation on its own. The claim rests on the
*convergence* of three independent signatures: the flat-top kurtosis, the
support settling on ±1.0, and the `d²` variance law of §4 that a fixed bounded
band implies. The error is a random per-km pace on a bounded band —
`pace ∈ [2, 4] min/km` in the original units.

Three consequences, each used later:

1. **Squared-error loss is not the likelihood.** MSE is maximum-likelihood only
   for Gaussian noise; here it has no such claim, which is why the model ranks on
   MAE and a robust (Huber) loss is defensible rather than arbitrary.
2. **The interval can be *exact*.** Bounded noise has a hard edge, so a finite
   band can cover the whole range — see §9.
3. **The variance law follows**, because a per-km term uniform on a fixed band,
   multiplied by distance, has variance `d²/3`; adding the file's rounding gives
   §4's `1/12 + d²/3`. §4 and §5 are the same fact seen two ways.

**The bound is exact, and §4 tests it.** Because the per-km term is bounded by
±1, the whole error obeys `|ε| ≤ d + 0.5` once the file's rounding is added. That
is a hard prediction with no free parameter. §4 checks it against the recovered
constants and finds it holds on all 860 normal rows, the only 23 exceptions
being the §2 incidents. This is the strongest form the claim takes anywhere in
the report. Not "consistent with uniform," but "the bound uniformity implies is
never crossed."

---

## 6. The systematic skeleton — every feature's weight, at a glance

**Claim:** the mean structure is **additive**, and every feature's contribution
can be read straight off one joint fit.

**Method:** fit all effects together on the clean population — intercept, pace
(distance), prep, saturating experience, weather, traffic, time-of-day, vehicle —
inverse-variance weighted (`1/(d² + 1/4)`, from §4). Estimating jointly is what makes the
weights clean: fitting weather and traffic in *separate* models lets each absorb
the other's variance and biases both. (Experience enters as `min(exp, 5)` — a
shape *assumed* here for a clean joint fit and only *validated* in §8, whose
hinge fit recovers both the slope and the 5-year knee with no shape imposed.)

```
intercept (base)          + 4.6 min
distance  (per km, pace)  + 3.0        prep (per min)       + 1.00
experience(per yr, ≤5)    − 0.98
weather:  Windy +2.7   Rainy +4.8   Foggy +6.8   Snowy +10.1
traffic:  Medium +4.9  High +9.9
time-of-day, vehicle:  all within ±0.4 of zero  → no effect
```

![every feature's weight](reports/figures/md_eda_weights.png)

This chart **is** the model. Continuous terms are minutes per unit: a kilometre
costs ~3 min (the pace), a minute of prep costs exactly 1 min, and a year of
experience saves ~1 min up to five years. Categorical terms are minutes versus
the baseline level. Weather and traffic climb a **near-integer ladder** — every
interval covers a clean integer, 3/5/7/10 and 5/10 (§7). `Time_of_Day` and
`Vehicle_Type` sit on zero: **no detectable effect, dropped**.

One honest caveat on that last point. Of the five time-of-day and vehicle
contrasts, four have intervals straddling zero outright. Only Scooter, at
−0.4 [−0.7, −0.1], excludes it. But these are individual contrasts, and the
question is whether the *feature* carries signal. That is a family-level test,
and §7 runs it: `Time_of_Day` F = 0.71 (p = 0.55) and `Vehicle_Type` F = 0.75
(p = 0.47), both far from significant, with the marginal one-way ANOVAs (F =
0.37 and 0.29) agreeing. Across five contrasts, one landing just outside its
interval is roughly what chance produces. Both features stay dropped — on the
family tests, not on a claim that every contrast is visibly zero.

### Preparation time enters the clock directly

One term deserves its own look, because it is the cleanest relationship in the
data: preparation time adds **minute-for-minute**.

![prep is minute-for-minute](reports/figures/md_eda_prep.png)

The prep partial residual — delivery time with distance, experience, weather and
traffic removed — rises one-for-one with preparation time. The raw points carry
the pace noise; **denoising them with the noise weights of §4** (the teal bin
means) collapses the scatter onto a line of slope **1.00**, indistinguishable
from one. Every extra minute in the kitchen is an extra minute to the door, with
no distance scaling — exactly what you would expect from a clock that starts
before the courier leaves.

Two features remain subtle enough to need a dedicated proof: that weather and
traffic are *flat* (don't scale with distance) — §7 — and that experience
*saturates* — §8.

---

## 7. Conditions — additive, not multiplicative: the formal tests

**Claim:** weather and traffic add **fixed minute penalties** with no distance
interaction (a longer trip in the rain is not *proportionally* slower).

§3–5 already proved that the only multiplicative structure in the data is the
random pace on the distance term. What remains is to show the categorical
conditions are purely **additive**, and that is a testable null.

The penalties under test come from the same additive structure as §6: weather
and traffic estimated together, experience in its saturating §8 form. They are
refitted without the two features §6 proved inert, so the interaction tests
below do not run through columns carrying no signal. Dropping those columns
changes nothing that matters. Every penalty agrees with §6's to within 0.1 min,
and only Foggy crosses a rounding boundary — 6.82 in §6, 6.71 here — which is
why the two sections print it as +6.8 and +6.7. Weather **Windy +2.7, Rainy
+4.7, Foggy +6.7, Snowy +10.2** min; traffic **Medium +4.9, High +9.9** min.

Two tests establish the claim, taken one at a time in §7.1–§7.2. A significance
test asks whether an interaction exists at all. An effect-size test asks whether
it is anywhere near large enough to be the mechanism.

### 7.1 Interaction F-tests — weather and the joint test stay additive; traffic is borderline

Add `distance × condition` columns to the joint fit and ask, with nested-model
F-tests per family and jointly, whether they cut the weighted residual more than
chance allows (H₀ additive: no interaction terms):

| nested F-test | F | p |
|:--|--:|--:|
| distance × Weather | 0.09 | 0.99 |
| distance × Traffic | 3.18 | 0.04 |
| joint — all distance × condition terms | 1.10 | 0.36 |

**Reading the table.** The test compares two *nested* fits: a restricted one
with flat penalties only, and a full one with the same terms plus `q` extra
`distance × level` columns. Both use the same weighted least squares on the same
rows, so those `q` columns are the only difference between them.

- **F** = `[(RSS_restricted − RSS_full) / q] ÷ [RSS_full / (n − k)]`: the
  residual the new columns removed, per column added, over the residual still
  left, per remaining degree of freedom. Any column removes *some* residual by
  chance, and **F ≈ 1 is exactly how much** — so F is read against 1, not
  against 0. Weather's F = 0.09 means its interaction columns explained *less*
  than noise alone would have.
- **p** = the probability of an F at least this large *if every interaction
  coefficient were truly zero*. It is not the probability that the null is true.
  Weather (0.99) and the joint test (0.36) give no reason to leave the additive
  form; traffic's 0.04 sits just past the conventional threshold.
- Neither number measures **size**. p answers only "how surprising under H₀",
  and a large sample can make a negligible interaction significant. That is why
  the borderline traffic reading is settled in §7.2 by measuring the slope
  rather than by re-arguing its p.

Two candidate features never enter at all. One-way F-tests on the joint-fit
residual give `Time_of_Day` F = 0.71 (p = 0.55) and `Vehicle_Type` F = 0.75
(p = 0.47). That is the same statistic asked of a simpler question — whether a
feature's level means differ at all — answering no.

**Verdict:** the additive null survives everywhere but one reading — distance ×
Traffic at p = 0.04 — which §7.2 settles on effect size.

### 7.2 The one borderline reading — the fitted slope is a tenth of what proportionality needs

The distance × Traffic family reads p = 0.04 in §7.1, the only test past its
threshold. The F-test asks whether the interaction slope is exactly zero; the
multiplicative hypothesis needs it *large* — and how large is fixed by
arithmetic. So rather than argue which side of 0.05 the reading falls on, I
measure the effect the test is looking for. For each level I refit that level's
penalty against distance and read off its slope — **in min/km: how much that
level's penalty grows per extra kilometre travelled.** Additive means 0, flat at
every distance; multiplicative means a slope large enough to carry the whole
penalty. The script prints all eight, then the scale check:

```
   per-level distance slope of the penalty (want ≈ 0):
     Clear -0.00  Windy +0.03  Rainy +0.01  Foggy -0.04  Snowy -0.01
     Low -0.07  Medium +0.03  High +0.09
   scale check: multiplicative High would need slope ≈ +0.95 min/km; fitted +0.09 (High-traffic mean distance 10.4 km)
```

Every level sits within ±0.1 min/km of zero, including both terms of the
borderline family. Scale settles it. The additive fit says High traffic costs a
flat **+9.9 min at every distance**. A genuinely multiplicative High penalty
would climb from zero with distance yet still average +9.9 min over High-traffic
trips, and that requires **+0.95 min/km** — 9.9 divided by the 10.4 km mean
High-traffic distance. The fitted slope is **+0.09 min/km**, a tenth of that.

**Verdict:** any distance-proportional component in the traffic penalties is
bounded at roughly a tenth of what proportionality would require. The p = 0.04
is a bound, not a signal — a real but tiny departure from perfect flatness, far
too small to be the mechanism.

![conditions](reports/figures/md_eda_conditions.png)

The same conclusion, per level. There is one panel per non-baseline level, with
Clear and Low as the 0 reference. Teal is the fitted penalty vs distance, with
its 10,000-resample 95% bootstrap band. Amber dotted is the multiplicative
counterfactual `penalty · d/d̄` — the level's penalty rescaled to grow with
distance from zero, where d̄ is the level's own mean trip distance. The dots are
noise-weighted binned means.

Every teal line is flat, and every amber ray climbs out of its band. The penalty
is the same on a short trip as on a long one. Because each level's interval
covers a clean integer, the recovered penalties round to a tidy ladder: weather
**{Clear 0, Windy 3, Rainy 5, Foggy 7, Snowy 10}** and traffic **{Low 0,
Medium 5, High 10}**.

Two details keep the tests clean. First, experience enters in the saturating
form of §8. With a plain linear term instead, the leftover misfit correlates
with distance, and the **joint** interaction F rises from 1.10 to 1.97
(p = 0.07). Nothing but functional-form misfit pushed that reading toward the
threshold, which is why the interaction tests use `min(exp, 5)`.

Second, incidents stay held out, as everywhere since §2. Weighted least squares
is not robust, so folding the detached ~3% back in would bias the penalties and
widen every standard error.

---

## 8. Experience — −1 minute per year, saturating at five

**Claim:** experience reduces delivery time by **about one minute per year** and
then **saturates near five years** — both the slope *and* the knee are
recoverable from this sample.

**Method — let the noise law do the work.** The experience effect is
distance-*independent* (a flat minute shift), while the noise scales with
distance (§3–5). So the effect stands clearest where the noise is smallest — on
**short trips**. The key move is to **weight by the recovered noise law**
`1/(d² + 1/4)`, which leans on those low-noise short trips without over-trusting
them (§4.1). Then fit the per-level effects (no shape imposed), fit
`effect = slope · min(exp, cap)`, and bootstrap both parameters.

```
per-level effect vs 0 yrs:  1:−1.0  2:−1.9  3:−2.5  4:−3.4  5:−5.0  6:−5.1  7:−4.8  8:−5.0  9:−4.7
successive differences:     −1.0  −0.9  −0.7  −0.8  −1.6  |  −0.0  +0.3  −0.2  +0.3
recovered hinge:  slope −0.93 min/yr (90% CI [−1.01, −0.84]),  knee 5.3 yr (90% CI [5.0, 5.7])
```

![experience saturates](reports/figures/md_eda_experience_levels.png)

The per-level effects fall by almost exactly one minute per year to year five,
then flatten. The successive differences run ≈ −1 through year 5 and ≈ 0 after —
the signature of "one minute per year of experience, then no further benefit."

Fitting the capped-linear shape recovers a slope of **−0.93 min/yr** and a knee
at **5.3 years**. The bootstrap intervals on both (90%, 4,000 resamples) cover
the round values −1 and 5. Saturation was already certain, since levels 5–9 are
statistically indistinguishable, and now the knee is pinned too. In the model
card this reads simply: **−1 min/yr, capped at 5 years**, i.e.
`− min(experience, 5)`.

---

## 9. What the noise dictates for prediction — the interval

**Claim:** because the error is bounded and uniform, the honest prediction is the
**full range**, not a confidence interval.

**Test + figure:** read the distance-scaled edge off the incident-free lower side
of the residual, and compare it to a Gaussian 95% band. The incidents (§2) are
out of population — marked in red, fed to the other population, never fitted.

```
full-range band     ±(1.01·d + 0.6)   covers 98.5% of normal deliveries (in-sample), finite width
Gaussian 95% band   ±13.0 (constant)  covers 93.1%, and is the wrong shape entirely
```

![the interval](reports/figures/md_eda_interval.png)

The amber band is distance-scaled and bounded. It hugs the fan and covers 98.5%
of the normal deliveries it was read from, with a *finite* width — the shape of
a promise: "this trip will take between here and here."

Two notes keep that honest. First, the coverage is **in-sample**, since the band
is read off the same rows it is scored on here. The *shipped* band is
recalibrated and evaluated on held-out data in
[model_notes.md](model_notes.md). Second, the pipeline follows this section's
complete-case discipline end to end. Rows missing a predictive field are
dropped, never imputed, and a served request that omits a field is answered
under a worst-case assumption rather than a guess.

The band read blind off the residuals, **±(1.01·d + 0.6)**, is within rounding
of the exact bound §4 derives from the recovered process, **±(d + 0.5)**. Two
completely different routes reach the same edge — one fitted to a percentile of
the residual, one predicted from a `Uniform(2,4)` pace.

Coverage is 88% in the shortest bin and 98–100% everywhere else. That short-bin
dip is not the band being wrong. It is the *model* being imprecise there: at
1 km the process allows only ±1.5 min of total error, and the fitted constants
cannot be pinned that finely from 883 rows.

A constant Gaussian 95% prediction band — ±13.0, in the comparison above — is
wrong twice over. It presumes Gaussian tails that do not exist, so there is no
tail to trade off. And it ignores the distance scaling, so it over-covers short
trips and under-covers long ones.

**This is the rule.** Determine the error distribution first, then let it choose
the interval. Uniform, bounded error → the full bounded range, because any
narrower band arbitrarily excludes feasible outcomes and "95%" is a
tail-trading idea with no meaning under hard support. Had the error been
normal, a 95% prediction interval would have been exactly right; it is not, so
it is not.

---

## 10. The recovered model — weights & rules

Everything above collapses to one card. This is what EDA recovered, blind, from
the 883 complete rows — enough to write the model down:

```
Delivery_Time_min  ≈  4.6                              base minutes
                    +  3.0 · Distance_km               pace  (± a random 2–4 min/km; §5)
                    +  1.0 · Preparation_Time_min      minute-for-minute
                    −  min(Courier_Experience_yrs, 5)  ≈ −1 min/yr, capped at 5 yr
                    +  Weather  { Clear 0, Windy 3, Rainy 5, Foggy 7, Snowy 10 }
                    +  Traffic  { Low 0, Medium 5, High 10 }
                    (  then rounded to the nearest minute )

Time_of_Day, Vehicle_Type:  no effect — drop them.
```

**The rules that come with it**

1. **Noise is a random per-km pace, not additive error.**
   Variance is `1/12 + d²/3` (§4). The `1/12` is the file's own rounding, and
   there is no other additive term. The per-km error is `Uniform(−1, 1)` (§5).
   Weight every fit by `1/(d² + 1/4)`, rank on MAE, and use a robust loss —
   robust for the *mean*, not just the ranking. With 3% exogenous shocks in the
   rows, least squares alone biases every constant by ~1 minute (§4).
2. **The honest interval is the full bounded range** `±(d + 0.5)` — exact,
   finite, distance-scaled, covering 100% of normal deliveries (§9; the
   shipped, held-out-evaluated version is in
   [model_notes.md](model_notes.md)). Not a Gaussian prediction interval.
3. **~3% of deliveries are exogenous incidents** (+30–60 min), detached from the
   normal population and unpredictable from any feature (§2). Don't model them;
   don't let them widen everyone's interval. A robust loss absorbs them.
4. **The achievable ceiling is set by the noise, not the algorithm:**
   `MAE ≈ 5.0 min`, `R² ≈ 0.89` (§4). A model near that ceiling is done; the gap
   to it is what's left to win.

The estimated weights (§6) fall on a clean integer ladder — each 95% interval
covers the tidy value shown — which is why the card rounds without apology. A
junior handed this table, the noise rule, and the interval rule has the whole
generating process.

---

## Limitations

Stated before the conclusions, because each one bounds how far a conclusion
should be carried.

- **Sample size and thin cells.** Every estimate rests on 883 complete rows,
  and the rarest condition levels contribute few of them. The integer ladder
  is a *rounding* of estimates whose intervals cover those integers (§6–7),
  not an exact recovery; the thinnest cells carry the widest intervals.
- **Missingness is ignorable on tested evidence, not by proof.** The
  complete-case design rests on tests of missingness against the target (§1).
  Those tests would miss dependence on something unobserved; the finding is
  *consistent with* MCAR, and the design inherits that assumption.
- **The noise shape is read at long range.** `Uniform(−1, 1)` is established
  where distance is large enough for the file's integer rounding not to blur the
  shape (d ≥ 8, n = 515; §5). Three caveats follow. At short range the shape is
  inferred from the variance law rather than seen directly. The support edge is
  an empirical percentile, not a parameter with a standard error. And the KS
  tests estimate their location from the sample, so their p-values are
  approximate rather than exact.
- **The recovered constants are exact only up to the bound test.** The
  hard-bound check (§4) confirms the *form* of the process and pins the pace
  band, but a base of 4.4, 4.5, 4.6 or 4.7 gives the identical 23 violations —
  the test cannot separate them. The joint fit's interval for the base is
  [4.12, 5.14]. So "base 4.5" is a reading within a ±0.3 window, not a proof.
- **The short-trip residuals of the fitted model exceed the whitened bound.**
  Below 1.5 km (50 rows) about a fifth sit outside `±√3` and the whitened SD is
  ≈1.5. This is estimation error in the mean, not a defect in the noise law:
  on those same 50 rows the breach rate falls to 6.0% when the exact constants
  replace the fitted ones (§4.1). It is irreducible at this sample size, and it is why the
  §9 band covers only 88% in that bin against 98–100% elsewhere.
- **The robust working model buys correctness at some efficiency.** Huber with
  k = 1.345 is what stops the 23 incidents biasing every constant by ~1 min,
  and without it the variance analysis manufactures an additive floor that the
  process does not have. The cost is the usual one: on genuinely uniform errors
  a Huber fit discards a little information in the tails.
- **The §9 coverage is in-sample.** The 98.5% is measured on the rows the
  band's edge was read from. The shipped band is recalibrated and scored on
  held-out data in [model_notes.md](model_notes.md); that, not §9, is the
  deployable number.
- **Residual-based findings are conditional on the working model.** The
  variance law (§4) and the interval (§9) are read off the residuals of a
  fitted structure; misspecification there would propagate into both. The
  formal additive-vs-multiplicative tests (§7) bound this risk but cannot
  eliminate it.
- **Weights are descriptive, not causal.** The coefficients describe this
  file's generating process. The experience effect, for instance, is what the
  data shows across couriers of different tenure — not the causal return to
  training a courier for another year.
- **One static file.** Beyond a coarse time-of-day label the data carries no
  timestamps, routes, or geography, so stationarity cannot be tested and
  nothing here says the constants transfer elsewhere (see
  [strategic_reflections.md](strategic_reflections.md) §2 for what should).
- **"Unpredictable" means from these features.** The incident tail defeats
  every feature in the file (AUC ≈ 0.5, §2); richer operational signals —
  live GPS, courier state — might yet anticipate it. And the ~3% rate is
  estimated from ~23 rows, so it carries wide uncertainty of its own.

---

## Conclusions — what EDA recovered, blind

| the process | recovered from the file by |
|---|---|
| tail = **detached, exogenous** 3%, set aside first | §2 GMM BIC, empty valley, AUC ≈ 0.5 |
| noise is a random per-km **pace**, not additive error | §3 residual SD ≈ 0.58·d, §5 per-km kurtosis −1.18, KS-uniform |
| variance law `= 1/12 + d²/3`, derived not fitted, and **tested**: `\|r\| ≤ d + 0.5` holds on 860/883 rows, the 23 exceptions being exactly the §2 incidents | §4 hard-bound test |
| **weight rows by 1/(d² + 1/4)** (inverse variance; the 1/4 is (1/12)/(1/3)) | §3–4 heteroscedasticity |
| **pace** ≈ 3 min/km, **prep** +1 min/min | §6 joint fit + prep partial-residual |
| weather/traffic = **flat penalties, no distance interaction** | §7 interaction F-tests + per-level slope scale check |
| weather **{3,5,7,10}**, traffic **{5,10}** (integer ladder) | §6–7 joint fit, intervals cover integers |
| time-of-day, vehicle = **noise** | §6–7 family F ≈ 0.7, p ≈ 0.5 (0.55, 0.47) |
| experience = **−1 min/yr, saturating at ~5 yr** | §8 short-trip-weighted per-level fit + hinge bootstrap |
| achievable **ceiling** MAE ≈ 5.0 / R² ≈ 0.89 | §4 derived variance law |
| interval = **full bounded range** ±(d + 0.5), exact | §5 uniform → §9, verified in §4 |

Every row of that table was reached from the 883 complete rows alone, with no
imputed value in any fit. Isolating the tail *first* (§2) is what keeps the rest
clean. Every fit that follows runs on the normal population, so the recovered
weights, slopes, and bounds are not blurred by the exogenous 3%. The modelling
report ([model_notes.md](model_notes.md)) turns each of these findings into a
modelling decision, and links back here for the justification.

The durable conclusion is the order of operations itself. Establish what the
noise *is* before choosing an estimator, and let the recovered law pick the
weights, the loss, and the promise. On this file, that sequence recovers the
whole generating process on one card. On the next file, it is the part worth
keeping.
