"""Inference: the one entry point anything outside the pipeline should call.

Training writes a single self-describing artifact (`final_model.pkl`); this
module loads it and turns raw delivery details into an estimate. Nothing here
re-derives a feature or a constant — every number comes from the artifact, so
serving cannot drift away from what was trained.

    from model_pipeline.serve import estimate
    estimate([{"Distance_km": 7.9, "Preparation_Time_min": 12}])

The product is a **range**, not a point. The EDA found the error is a bounded
random pace rather than a Gaussian, so the band is the full range
±(a·distance + c) — a finite guarantee — not a confidence level. See EDA §5.
"""

import pickle
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ARTIFACT = HERE / "final_model.pkl"

# The artifact pickles `features.Featurizer` and `eda_derived.PaceWeighted` under
# their bare module names, because training runs these files as scripts. Serving
# imports this file as `model_pipeline.serve`, so the same names have to resolve
# here too — otherwise the unpickle fails outside the training directory.
for _p in (HERE, HERE / "candidates"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# Every column the featurizer may look for. Absent keys arrive as NaN and are
# resolved by the worst/best-case policy below — never by imputation.
SCHEMA = ["Distance_km", "Preparation_Time_min", "Courier_Experience_yrs",
          "Weather", "Traffic_Level", "Time_of_Day", "Vehicle_Type"]

REQUIRED = ["Distance_km", "Preparation_Time_min"]


@lru_cache(maxsize=1)
def load_bundle():
    """Load the trained artifact once per process."""
    if not ARTIFACT.exists():
        raise FileNotFoundError(
            f"{ARTIFACT} not found — run `python model_pipeline/final_model.py`")
    with open(ARTIFACT, "rb") as fh:
        return pickle.load(fh)


def _frame(records):
    df = pd.DataFrame(list(records))
    missing = [c for c in REQUIRED if c not in df.columns or df[c].isna().any()]
    if missing:
        raise ValueError(f"missing required field(s): {', '.join(missing)}")
    if (df["Distance_km"] <= 0).any():
        raise ValueError("Distance_km must be positive")
    for c in SCHEMA:
        if c not in df.columns:
            df[c] = np.nan
    return df[SCHEMA]


# A request may omit weather, traffic or experience. Nothing is imputed —
# the estimate simply assumes the WORST case for whatever is unknown, so the
# quote can only err on the safe side: the delivery arrives no later than
# promised. The interval stays honest about the asymmetry by taking its low
# edge from the BEST case, so the range spans everything the unknown fields
# allow. (Experience saturates at 5 years — the hinge — so 5 is "best".)
WORST = {"Weather": "Snowy", "Traffic_Level": "High",
         "Courier_Experience_yrs": 0.0}
BEST = {"Weather": "Clear", "Traffic_Level": "Low",
        "Courier_Experience_yrs": 5.0}


def estimate(records):
    """Point estimate plus the full-range band, one dict per input record.

    Missing optional fields are not imputed: the point estimate and the upper
    edge assume the worst case for them, the lower edge the best case. A
    fully-specified request gets the plain ±(a·d + c) band.
    """
    bundle = load_bundle()
    df = _frame(records)
    f = bundle["featurizer"]

    assumed = [sorted(k for k in WORST if pd.isna(row[k]))
               for _, row in df.iterrows()]
    hi_case = df.fillna(WORST)
    lo_case = df.fillna(BEST)
    point = f.decode_prediction(
        bundle["model"].predict(f.transform(hi_case)), hi_case)
    point_lo = f.decode_prediction(
        bundle["model"].predict(f.transform(lo_case)), lo_case)

    a, c = bundle["interval"]["a"], bundle["interval"]["c"]
    half = a * df["Distance_km"].to_numpy(float) + c
    return [
        {
            "predicted_delivery_time_min": round(float(p), 1),
            "interval_low_min": round(float(max(pl - h, 0.0)), 1),
            "interval_high_min": round(float(p + h), 1),
            "interval_width_min": round(float(p + h - max(pl - h, 0.0)), 1),
            "worst_case_assumed_for": fields,
            "model": bundle["name"],
        }
        for p, pl, h, fields in zip(point, point_lo, half, assumed)
    ]


def model_info():
    """Provenance for the loaded artifact — what it is and how good it is."""
    b = load_bundle()
    r = b["report"]
    return {
        "model": b["name"],
        "feature_design": b["design"],
        "trained_on_rows": b.get("trained_on"),
        "interval_rule": f"±({b['interval']['a']:.2f}·distance_km "
                         f"+ {b['interval']['c']:.1f}) min",
        "missing_field_policy": ("no imputation — the estimate assumes the "
                                 "worst case for omitted fields (Snowy / High "
                                 "traffic / 0 yrs), the interval's low edge "
                                 "the best case"),
        "interval_is": "full range of the bounded error, not a confidence level",
        "test_r2_normal_ops": round(r["test_r2_normal"], 4),
        "test_mae_normal_ops": round(r["test_mae_normal"], 3),
        "pct_of_r2_ceiling": round(r["pct_of_r2_ceiling"], 2),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(model_info(), indent=2))
    demo = [
        {"Distance_km": 3.2, "Preparation_Time_min": 10,
         "Courier_Experience_yrs": 6, "Weather": "Clear", "Traffic_Level": "Low"},
        {"Distance_km": 18.5, "Preparation_Time_min": 25,
         "Courier_Experience_yrs": 1, "Weather": "Snowy", "Traffic_Level": "High"},
        {"Distance_km": 9.0, "Preparation_Time_min": 15},   # unknown conditions
    ]
    print()
    for rec, out in zip(demo, estimate(demo)):
        print(f"   {rec['Distance_km']:5.1f} km  ->  "
              f"{out['predicted_delivery_time_min']:6.1f} min   "
              f"[{out['interval_low_min']:.1f}, {out['interval_high_min']:.1f}]")
