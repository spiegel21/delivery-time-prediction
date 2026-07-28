# Delivery time API

A prediction service over the shipped model. It returns a **range**, not just a
point estimate — see [error_insights.md](../error_insights.md) for why that is
the honest product here.

## Setup

```bash
pip install -r ../requirements.txt
python ../model_pipeline/final_model.py    # writes model_pipeline/final_model.pkl
```

The service loads that artifact at first request. If it is missing, every
endpoint returns **503** with a message telling you to train — it will not
start up pretending to work.

## Run

```bash
uvicorn api.main:app --reload    # from the repository root
```

Interactive docs: <http://127.0.0.1:8000/docs>

## Endpoints

| method | path | purpose |
|---|---|---|
| `GET` | `/health` | liveness, and whether the artifact loaded |
| `GET` | `/model-info` | which model is serving, its interval rule, its held-out scores |
| `POST` | `/predict` | an estimate for one delivery |

### `POST /predict`

Only `distance_km` and `preparation_time_min` are required. Everything else is
optional — and **nothing is imputed**. An omitted field is assumed to be its
worst case (Snowy, High traffic, novice courier): the point estimate and the
window's upper edge carry that assumption, the lower edge assumes the best
case, and the response lists the assumed fields in `worst_case_assumed_for`.
The quote can therefore only err early, never late — at a measured price
(a mean over-quote of +7.4 min for unknown weather, +5.8 for traffic, +3.5
for experience; see [error_insights.md §5](../error_insights.md)).

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{
        "distance_km": 12.0,
        "preparation_time_min": 20,
        "weather": "Rainy",
        "traffic_level": "High",
        "courier_experience_yrs": 3
      }'
```

```json
{
  "predicted_delivery_time_min": 72.4,
  "interval_low_min": 60.2,
  "interval_high_min": 84.6,
  "interval_width_min": 24.4,
  "worst_case_assumed_for": [],
  "interval_meaning": "Full range of the bounded error, not a confidence level: it covers essentially every normal delivery at this distance.",
  "incident_caveat": "~2.8% of deliveries hit an exogenous incident adding ~46 min. No feature predicts which, so the window above deliberately excludes them.",
  "model": "paceweighted_ols_w1/(d2+1/4)"
}
```

A minimal request works too — but note what it earns: with weather, traffic
and experience all unknown, the estimate assumes a snowstorm, heavy traffic
and a novice courier, and the window stretches down to cover the sunny-day
case instead:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"distance_km": 4.0, "preparation_time_min": 8}'
```

```json
{
  "predicted_delivery_time_min": 44.6,
  "interval_low_min": 15.2,
  "interval_high_min": 49.1,
  "interval_width_min": 33.8,
  "worst_case_assumed_for": ["Courier_Experience_yrs", "Traffic_Level", "Weather"]
}
```

Invalid input (missing or non-positive `distance_km`, an unknown weather level)
returns **422**, not a 500.

## How to read the response

**`interval_low_min` / `interval_high_min` are not a 95% confidence interval.**
The error in this process is bounded rather than Gaussian, so the service
quotes the *full range* the noise permits: `±(0.97 × distance_km + 0.5)`
minutes around the estimate. On held-out data it covers **99.4%** of normal
deliveries, and its coverage is flat across the whole distance range rather
than good on short trips and poor on long ones.

The window widens with distance because the error does — a random pace applied
over 19 km misses by more than the same pace over 2 km. A constant-width
window would be simultaneously too loose for short deliveries and too tight
for long ones. When fields are omitted it widens for a different reason: the
low and high edges are computed under the best- and worst-case levels of the
unknown fields, so the range spans what the request declined to say. A wrong
guess about weather would be worth a whole ten-minute penalty — bigger than
the entire pace band on a short trip — which is exactly why the service
assumes rather than guesses.

**The incident caveat is not boilerplate.** Roughly 3% of deliveries in the
file run ~45 minutes late (the service quotes ≈2.8%, the rate carried by the
shipped artifact), and no feature in the dataset anticipates which (AUC 0.525
against a 0.524 shuffled control). The quoted window deliberately excludes
them, because widening every estimate by 40 minutes to cover a 3% event would
make the estimate useless for the other 97%. Handle those through detection and
notification after dispatch, not through a wider promise.

## Design notes

- `model_pipeline/serve.py` is the only inference path, and it re-derives
  nothing — the model, the featurizer, and the interval constants all come out
  of one artifact, so serving cannot drift away from training.
- The request schema is intentionally wider than the model's feature set:
  `time_of_day` and `vehicle_type` are accepted and ignored, because they were
  tested and found inert (*p* ≈ 0.5). Callers should not have to know that, and
  if a future model uses them the contract does not change.
- The artifact is loaded once per process and cached.

## Not yet production

Missing before this is real: containerisation, authn/authz, structured logging
with the model version on every response, and load testing. See
[next_steps.md](../next_steps.md).
