"""API prototype: delivery-time estimation service.

Run (from the repo root, after `python model_pipeline/final_model.py`):
    uvicorn api.main:app --reload

Docs: http://127.0.0.1:8000/docs

The service returns a **range**, not just a point. The EDA found the error is a
bounded random pace rather than a Gaussian tail, so the honest product is a
finite window that covers essentially every normal delivery — see EDA_report.md
§5 and api/README.md.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from model_pipeline.serve import estimate, load_bundle, model_info

app = FastAPI(
    title="Delivery Time Estimator",
    description=(
        "Predicts food delivery time in minutes with a bounded full-range "
        "window. Estimates describe normal operations; ~3% of deliveries are "
        "exogenous incidents that no feature anticipates (see error_insights.md)."
    ),
    version="2.0.0",
)

# Read from the measured error report rather than pinned here, so the caveat
# cannot drift away from what the last evaluation actually found. The fallbacks
# apply only if errors.py has never been run.
_STATS = Path(__file__).resolve().parents[1] / "model_pipeline" / "error_stats.json"
try:
    _s = json.loads(_STATS.read_text())
    INCIDENT_RATE = _s["incident_rate"]
    INCIDENT_EXCESS_MIN = _s["incident_mean_excess"]
except Exception:
    INCIDENT_RATE, INCIDENT_EXCESS_MIN = 0.03, 45.0


class DeliveryRequest(BaseModel):
    """Raw delivery details. Optional fields may be omitted when unknown —
    nothing is imputed; the estimate then assumes the worst case for them, so
    the quote errs on the side that keeps the promise."""

    distance_km: float = Field(..., gt=0, le=100, description="Route distance in km")
    preparation_time_min: float = Field(..., ge=0, le=180, description="Kitchen prep time")
    courier_experience_yrs: Optional[float] = Field(None, ge=0, le=60)
    weather: Optional[Literal["Clear", "Windy", "Rainy", "Foggy", "Snowy"]] = None
    traffic_level: Optional[Literal["Low", "Medium", "High"]] = None
    time_of_day: Optional[Literal["Morning", "Afternoon", "Evening", "Night"]] = None
    vehicle_type: Optional[Literal["Bike", "Scooter", "Car"]] = None

    def to_record(self) -> dict:
        return {
            "Distance_km": self.distance_km,
            "Preparation_Time_min": self.preparation_time_min,
            "Courier_Experience_yrs": self.courier_experience_yrs,
            "Weather": self.weather,
            "Traffic_Level": self.traffic_level,
            "Time_of_Day": self.time_of_day,
            "Vehicle_Type": self.vehicle_type,
        }


class DeliveryEstimate(BaseModel):
    predicted_delivery_time_min: float
    interval_low_min: float
    interval_high_min: float
    interval_width_min: float = Field(
        ...,
        description=(
            "Width of the quoted window. Not a constant: it widens with "
            "distance, because the error is a random pace applied over it."
        ),
    )
    worst_case_assumed_for: list[str] = Field(
        ...,
        description=(
            "Optional fields the request omitted. Nothing is imputed: the "
            "estimate and the window's upper edge assume the worst case for "
            "these (Snowy / High traffic / novice courier), the lower edge "
            "the best case — so the delivery arrives no later than quoted. "
            "Empty for a fully-specified request."
        ),
    )
    interval_meaning: str
    incident_caveat: str
    model: str


def _bundle_or_503():
    try:
        return load_bundle()
    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc))


@app.get("/health")
def health() -> dict:
    _bundle_or_503()
    return {"status": "ok"}


@app.get("/model-info")
def info() -> dict:
    _bundle_or_503()
    return model_info()


@app.post("/predict", response_model=DeliveryEstimate)
def predict(req: DeliveryRequest) -> DeliveryEstimate:
    _bundle_or_503()
    try:
        result = estimate([req.to_record()])[0]
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    return DeliveryEstimate(
        **result,
        interval_meaning=(
            "Full range of the bounded error, not a confidence level: it covers "
            "essentially every normal delivery at this distance."
        ),
        incident_caveat=(
            f"~{INCIDENT_RATE:.1%} of deliveries hit an exogenous incident adding "
            f"~{INCIDENT_EXCESS_MIN:.0f} min. No feature predicts which, so the window "
            "above deliberately excludes them."
        ),
    )
