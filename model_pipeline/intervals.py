"""Prediction intervals — the shape the error dictates, validated held-out.

Point ETAs are the wrong product for a promise-keeping business, so the model
ships a range. The EDA (EDA.md §4) found the error is *bounded and uniform* — a
random per-km pace, not a Gaussian tail — so the honest interval is not a
confidence level but the **full range**: a finite band that covers essentially
every normal delivery. A "95% CI" would be the right answer only if the error
were normal; it is not.

Three rules are compared, all calibrated on training data and scored on the
held-out test split:

  constant    ± a fixed offset. The naive default — and the one that hides its
              failure inside a respectable-looking marginal number.
  scaled      ± q · distance, with q calibrated. Matches the distance scaling
              the error actually has.
  full-range  ± (a · distance + c): the bounded envelope. Because the noise has
              a hard edge, this covers ~all normal deliveries with finite width.

    python model_pipeline/intervals.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.linear_model import HuberRegressor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from data import TARGET, TRIM, blind, split  # noqa: E402
from features import Featurizer  # noqa: E402
from viz.theme import C, emit, note  # noqa: E402

DESIGN = "hinge"
CAL_FRAC = 0.35
COVER = 0.995              # target coverage for the full-range band
ALPHA = 0.20              # the 80% level, only to show the constant rule's failure


def _fit_point(Xa, ya):
    return HuberRegressor(epsilon=1.35, alpha=1e-4, max_iter=1000).fit(Xa, ya)


def build(train):
    """Fit the point model and calibrate all three interval rules, on disjoint
    slices of the training data so nothing is calibrated on its own fit."""
    rng = np.random.RandomState(5)
    idx = rng.permutation(len(train))
    n_cal = int(round(CAL_FRAC * len(train)))
    cal = train.iloc[idx[:n_cal]]
    fit = train.iloc[idx[n_cal:]]

    f = Featurizer(DESIGN).fit(fit)
    point = _fit_point(f.transform(fit), f.encode_target(fit))

    Xc = f.transform(cal)
    yc = cal[TARGET].to_numpy(float)
    dc = cal["Distance_km"].to_numpy(float)
    resid = yc - f.decode_prediction(point.predict(Xc), cal)
    keep = np.abs(resid) <= TRIM        # calibrate on normal ops only

    rules = {
        "constant": float(np.quantile(np.abs(resid[keep]), 1 - ALPHA)),
        "scaled": float(np.quantile(np.abs(resid[keep]) / dc[keep], COVER)),
        # full-range envelope a·d + c: fit the COVER-quantile of |resid| by
        # distance bin, then a line through those points.
        "full": envelope(dc[keep], np.abs(resid[keep])),
    }
    return f, point, rules


def envelope(d, absr):
    edges = np.quantile(d, np.linspace(0, 1, 9))
    cen, q = [], []
    idx = np.clip(np.digitize(d, edges[1:-1]), 0, len(edges) - 2)
    for b in range(len(edges) - 1):
        m = idx == b
        if m.sum() >= 10:
            cen.append(d[m].mean())
            q.append(np.quantile(absr[m], COVER))
    a, c = np.polyfit(cen, q, 1)
    return (float(a), float(c))


def predict_interval(kind, f, point, rule, df):
    p = f.decode_prediction(point.predict(f.transform(df)), df)
    d = df["Distance_km"].to_numpy(float)
    if kind == "constant":
        return p - rule, p + rule
    if kind == "scaled":
        return p - rule * d, p + rule * d
    if kind == "full":
        a, c = rule
        return p - (a * d + c), p + (a * d + c)
    raise ValueError(kind)


def score(lo, hi, y, d, tag):
    inside = (y >= lo) & (y <= hi)
    bands = pd.qcut(d, 5, labels=False)
    by = [float(inside[bands == b].mean()) for b in range(5)]
    return {"rule": tag, "coverage": float(inside.mean()),
            "width": float((hi - lo).mean()),
            "gap": max(by) - min(by), "by_band": by}


def main():
    train, test = split(blind())
    f, point, rules = build(train)
    y = test[TARGET].to_numpy(float)
    d = test["Distance_km"].to_numpy(float)
    err = f.decode_prediction(point.predict(f.transform(test)), test) - y
    normal = np.abs(err) <= TRIM        # score on normal operations

    rows = []
    for kind in ["constant", "scaled", "full"]:
        lo, hi = predict_interval(kind, f, point, rules[kind], test)
        rows.append(score(lo[normal], hi[normal], y[normal], d[normal], kind))
    res = pd.DataFrame(rows)
    print("\ninterval rules, scored on the held-out test split (normal ops)\n")
    print(res[["rule", "coverage", "width", "gap"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    a, c = rules["full"]
    print(f"\nfull-range band: ±({a:.2f}·d + {c:.1f}); "
          f"covers {res.iloc[2]['coverage']:.3f} of normal deliveries")
    print("coverage by distance quintile (short → long):")
    for r in rows:
        print(f"   {r['rule']:9s} " + "  ".join(f"{b:.2f}" for b in r["by_band"]))

    fig = go.Figure()
    colors = {"constant": C["neutral"], "scaled": C["support"], "full": C["accent"]}
    labels = {"constant": "constant ±k", "scaled": "scaled ±q·d",
              "full": f"full range ±({a:.2f}·d+{c:.1f})"}
    for r in rows:
        fig.add_trace(go.Scatter(
            x=[1, 2, 3, 4, 5], y=r["by_band"], mode="lines+markers",
            name=labels[r["rule"]],
            line=dict(color=colors[r["rule"]], width=2.5)))
    fig.add_hline(y=1.0, line=dict(color=C["ink"], width=1, dash="dot"))
    fig.update_layout(title="The constant interval fails at the extremes; the "
                            "bounded full-range band holds everywhere",
                      xaxis_title="distance quintile (short → long)",
                      yaxis_title="coverage (normal operations)")
    note(fig, "Coverage by distance, on held-out data. The constant-width rule "
              "over-covers short trips and under-covers long ones — its respectable "
              "marginal number hides the defect. The distance-scaled rule fixes the "
              "shape. The full-range band, ±(a·d+c), tracks the bounded error and "
              "covers ~99% of normal deliveries at every distance with a finite "
              "width — the guarantee that bounded uniform noise makes possible and a "
              "Gaussian confidence interval cannot.")
    emit(fig, "md_interval_coverage", height=470)
    res.drop(columns=["by_band"]).to_csv(HERE / "interval_results.csv", index=False)
    print()


if __name__ == "__main__":
    main()
