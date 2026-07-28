# Next steps

Where I would spend the next block of effort, ordered by expected value rather
than by interest. The first item is the only one that can still move accuracy.
Everything after it moves the *product* instead, which is where the remaining
value actually is.

---

## 0. The framing that orders this list

On normal operations the shipped model reaches **99.2% of the R² ceiling** the
data's own noise law implies
([model_notes.md §5](model_notes.md#5-the-bake-off)). That number is what makes
the rest of this list look the way it does. A better algorithm cannot help,
because the gap to the ceiling is a third of a percent. Only **better inputs**
or a **better product around the prediction** can.

---

## 1. Distance quality beats any algorithm

`Distance_km` dominates the error budget. Shuffling it costs **+16.12 min** of
MAE — more than every other feature combined, by a wide margin. It is also
almost certainly the crudest input: a straight-line or nominal distance standing
in for a route.

- Replace it with road-network distance, and add a routing-engine ETA as a
  feature. This is the industry pattern: predict a *residual* on top of a router
  rather than the duration from scratch.
- This is the one input lever with real headroom. A model at its noise ceiling
  can only improve if the noise itself shrinks, and a truer distance shrinks it.
- Cheap to evaluate: re-run `bakeoff.py` with the new column. Compare against
  the recomputed ceiling, not the old MAE — the ceiling moves too.

## 2. Detect incidents live, since they cannot be predicted

About 3% of deliveries run ~45 minutes late, and **no feature anticipates
which** (AUC 0.525, 95% CI 0.394–0.655, against a 0.524 shuffled control — a
dead heat with chance). Prediction is closed off. That is a measured result, not
a modelling gap. Detection is not closed off.

- Trigger on elapsed time crossing the upper band, on GPS stall, or on a courier
  failing to reach the restaurant by the predicted prep completion.
- The product is proactive notification and recovery, not a wider window. At 3%
  incidence, widening every customer's estimate by 40 minutes would destroy the
  estimate for the 97% who are fine.
- Measure it in refund cost and complaint rate, not in MAE. MAE cannot see it.

## 3. Protect and enrich the live feature feeds

Nothing is imputed. A request that omits a field is answered under the
worst-case assumption for it, so a lost feed costs a systematic over-quote
rather than a hidden error. Forcing each field to its worst level across the
held-out split prices the omission:

| field lost | mean over-quote |
|---|---:|
| Weather | **+7.4 min** |
| Traffic level | +5.8 min |
| Courier experience | +3.5 min |

- **Weather is the field worth engineering for.** An unknown weather level makes
  every quote carry a snowstorm that usually is not happening. No other field's
  absence costs half as much.
- Serve these from a feature store rather than trusting them to arrive on the
  request. The API accepts them as optional inputs, and the response reports
  which fields it had to assume (`worst_case_assumed_for`). So the omission rate
  is already loggable per field. What remains is aggregating it, which tells you
  whether this item matters at all.

## 4. Interval v2 — earn the conditional width

The shipped band is `±(0.97·d + 0.5)`. It covers 99.4% of normal deliveries with
flat coverage across every distance quintile, and a request with missing fields
gets the same band around a worst-case estimate. Two extensions this item used
to list:

- **Handle missing inputs honestly — shipped, as policy rather than width.** The
  conditional-coverage check found exactly the failure it predicted. Under the
  old imputing pipeline, rows with a guessed field were covered at ~60–70% below
  5 km while pooled coverage looked healthy. The resolution was not a wider band
  but a different contract: nothing is imputed, and an omitted field is assumed
  worst-case, so the quote errs early rather than failing late. The open work is
  the price (§3), and a feature store makes it moot.
- **Condition-adaptive width** — a wider band in snow than in clear — is
  mechanically easy and **not yet earned**. With 11 snowy rows in the held-out
  split, any per-condition width estimate is noise. Blocked on data, and worth
  saying so rather than shipping a plausible-looking version.

## 5. Courier-level effects

The model sees experience as a number, capped at five years. Persistent
per-courier speed differences beyond that are plausible and unmodelled.

- A mixed-effects model or target encoding on courier id would test it.
- It requires courier ids, which this dataset does not carry. See the SQL work
  in [sql/sql_insights.md](sql/sql_insights.md), written against a schema where
  they exist.
- Watch for the obvious trap: a courier "speed" effect that is really a route or
  zone assignment effect.

## 6. Targeted collection for thin conditions

Snow shows the largest coefficient in the model (**+10.2 min**) on **11 held-out
rows**. Fog is similarly thin. These are the cells where the per-delivery effect
is largest and the evidence weakest.

- Deliberately collect and label adverse-condition deliveries rather than
  waiting for them to accumulate.
- This is also the blocker on item 4's condition-adaptive width. Roughly a
  hundred rows per level are needed before conditional estimates stop being
  noise.

---

## Engineering and platform

- **Containerise the API**, add authn/authz, structured logging with a
  model-version field on every response, and load tests.
- **Data contracts** on ingest: schema, bounds, and null-rate checks that fail
  the pipeline rather than the model.
- **Log coefficients on every retrain.** For a linear model this is the earliest
  interpretable drift signal available. A pace moving from 3.1 to 3.6 min/km is
  a real operational change, visible well before pooled MAE moves.
- **Monitor band coverage by distance quintile**, not pooled coverage. Pooled
  coverage can look healthy while long trips fail systematically. That is exactly
  the failure the constant-width rule exhibited: 1.00 on the shortest quintile,
  0.40 on the longest.
- **Incident rate as a control band** (~2–4%). Sustained excursions are an
  operational signal precisely because features cannot explain them.

## Experimentation

- **A/B distance-scaled windows against fixed promise windows**, scored on
  complaint rate and refund cost rather than MAE. Given the model is at its
  accuracy ceiling, this is where the remaining value lives.
- **Backtest the incident escalation trigger** against historical refunds before
  building the notification path, to size the prize first.

---

## Deliberately not doing

- **Chasing a better model family.** The top 10 bake-off candidates are
  separated by less than their fold-to-fold SD, and the winner sits at the noise
  ceiling. Further search would be fitting the CV split.
- **A two-stage incident classifier.** Tested and refuted at AUC 0.53 against a
  0.52 shuffled control. Building it anyway would ship a component that cannot
  work.
- **Deep learning on 1,000 rows.** The bake-off already shows bagged trees
  losing by +1.78 min, because they cannot extrapolate a linear trend. Adding
  capacity is the wrong axis when the hypothesis class already contains the
  truth.
