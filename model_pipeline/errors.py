"""When and why the shipped model fails — measured on the held-out split.

The error budget splits cleanly in two, and conflating them is what makes ETA
models look worse than they are:

  * **Normal operations (~97%).** The miss is the irreducible random pace the
    EDA recovered. It grows with distance because the noise is multiplicative,
    and it is bounded — which is why the product quotes a range.
  * **Incidents (~3%).** A detached population, tens of minutes late, that no
    feature anticipates. Included in a headline MAE they dominate it; treated
    as a separate regime they are a caveat, not a modelling failure.

This script measures both, checks whether the incidents are predictable (they
are not), and prices the cost of serving a request with fields missing.

    python model_pipeline/errors.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE / "candidates"))
from data import TARGET, TRIM, blind, split, usable  # noqa: E402
from features import Featurizer  # noqa: E402
from eda_derived import CANDIDATES as EDA_CANDIDATES  # noqa: E402
from viz.theme import C, WEATHER_ORDER, TRAFFIC_ORDER, emit, note  # noqa: E402

WINNER = "paceweighted_ols_w1/(d2+1/4)"
DESIGN = "hinge"
SEED = 3


def fitted():
    train, test = split(blind())
    f = Featurizer(DESIGN).fit(train)
    est = clone(EDA_CANDIDATES[WINNER]).fit(f.transform(train),
                                            f.encode_target(train))
    pred = f.decode_prediction(est.predict(f.transform(test)), test)
    err = pred - test[TARGET].to_numpy(float)
    return f, est, train, test, pred, err


def band():
    """The shipped band, so coverage is judged by what actually ships.

    Deliberately has no fallback: a hardcoded default would let this script
    publish coverage for a band that is not the one in the artifact, and
    nothing in the output would say so.
    """
    import pickle
    art = HERE / "final_model.pkl"
    if not art.exists():
        raise FileNotFoundError(
            f"{art} not found — run `python model_pipeline/final_model.py` "
            "first; the error report is about the shipped band.")
    with open(art, "rb") as fh:
        iv = pickle.load(fh)["interval"]
    return iv["a"], iv["c"]


def main():
    f, est, train, test, pred, err = fitted()
    y = test[TARGET].to_numpy(float)
    d = test["Distance_km"].to_numpy(float)
    # "Incident" means *late* — the exogenous population the EDA isolated.
    # The normal-operations mask stays two-sided, so an implausibly early
    # delivery is excluded from the normal score too rather than quietly
    # cancelling a late one in the incident average.
    inc = err < -TRIM
    early = err > TRIM
    normal = ~(inc | early)

    a, c = band()
    half = a * d + c

    stats = {
        "n_test": int(len(test)),
        "mae_all": float(np.abs(err).mean()),
        "rmse_all": float(np.sqrt((err ** 2).mean())),
        "mae_normal": float(np.abs(err[normal]).mean()),
        "rmse_normal": float(np.sqrt((err[normal] ** 2).mean())),
        "bias_normal": float(err[normal].mean()),
        "n_incidents": int(inc.sum()),
        "n_early_outliers": int(early.sum()),
        "incident_rate": float(inc.mean()),
        "incident_mean_excess": float(-err[inc].mean()) if inc.any() else None,
        "incident_share_of_abs_error": float(
            np.abs(err[inc]).sum() / np.abs(err).sum()),
        "band_rule": f"±({a:.2f}·d + {c:.1f})",
        "band_coverage_normal": float((np.abs(err[normal]) <= half[normal]).mean()),
        "band_coverage_all": float((np.abs(err) <= half).mean()),
        "band_mean_width": float(2 * half.mean()),
    }

    # ---- is the model biased anywhere it shouldn't be? -------------------
    q = pd.qcut(d, 5, labels=False)
    by_dist = []
    for b in range(5):
        m = (q == b) & normal
        by_dist.append({
            "quintile": b + 1,
            "distance_mid": float(d[q == b].mean()),
            "mae": float(np.abs(err[m]).mean()),
            "bias": float(err[m].mean()),
            "coverage": float((np.abs(err[m]) <= half[m]).mean()),
        })
    stats["by_distance"] = by_dist

    # ---- error by condition ---------------------------------------------
    def by_level(col, order):
        out = []
        vals = test[col]
        for lvl in order:
            m = (vals == lvl).to_numpy() & normal
            if m.sum() >= 5:
                out.append({"level": lvl, "n": int(m.sum()),
                            "mae": float(np.abs(err[m]).mean()),
                            "bias": float(err[m].mean())})
        return out

    stats["by_weather"] = by_level("Weather", WEATHER_ORDER)
    stats["by_traffic"] = by_level("Traffic_Level", TRAFFIC_ORDER)

    # ---- are the incidents predictable? ----------------------------------
    # Same test as EDA §2, but against the *shipped* model's own misses.
    #
    # Three things this has to get right to mean anything:
    #  * the label must come from out-of-fold residuals, or 800 of the 1,000
    #    rows are scored in-sample and their misses are shrunk toward zero,
    #    which biases the label — in the direction that flatters the claim;
    #  * the shuffled control must be trained AND scored on the *same*
    #    permutation, or it is random-vs-random and pinned at 0.5 by
    #    construction, detecting nothing;
    #  * with ~30 positives the point AUC is noisy, so it ships with a
    #    bootstrap interval rather than as a bare number.
    # Usable rows only (nothing is imputed anywhere in the pipeline), and
    # deliberately INCLUDING incidents — they are the positives this test
    # needs; the data policy drops them from fits, not from questions about
    # whether they could have been foreseen.
    full = usable(blind())
    Xf = Featurizer("raw").fit(full).transform(full)
    reg_oof = cross_val_predict(clone(EDA_CANDIDATES[WINNER]),
                                Featurizer(DESIGN).fit(full).transform(full),
                                full[TARGET].to_numpy(float), cv=5)
    err_oof = reg_oof - full[TARGET].to_numpy(float)
    label = (err_oof < -TRIM).astype(int)      # "late by more than TRIM"

    auc = auc_shuffled = auc_lo = auc_hi = None
    if label.sum() >= 10:
        clf = GradientBoostingClassifier(random_state=SEED)
        p = cross_val_predict(clf, Xf, label, cv=5, method="predict_proba")[:, 1]
        auc = float(roc_auc_score(label, p))

        rng = np.random.RandomState(SEED)
        y_perm = rng.permutation(label)        # one permutation, used twice
        p_perm = cross_val_predict(clf, Xf, y_perm, cv=5,
                                   method="predict_proba")[:, 1]
        auc_shuffled = float(roc_auc_score(y_perm, p_perm))

        boot = []
        for _ in range(2000):
            i = rng.randint(0, len(label), len(label))
            if 0 < label[i].sum() < len(i):
                boot.append(roc_auc_score(label[i], p[i]))
        auc_lo, auc_hi = (float(np.percentile(boot, 2.5)),
                          float(np.percentile(boot, 97.5)))
    stats["incident_auc"] = auc
    stats["incident_auc_ci95"] = [auc_lo, auc_hi]
    stats["incident_auc_shuffled_control"] = auc_shuffled
    stats["n_incidents_full"] = int(label.sum())
    stats["incident_label"] = "out-of-fold residual < -%.1f min (late)" % TRIM

    # ---- what does a missing field cost at serving time? -----------------
    # Nothing is imputed: serving assumes the WORST case for an omitted field,
    # so the cost of missing one is a deliberate, one-sided over-quote rather
    # than a symmetric error. Price it by forcing each field to its worst
    # level across the held-out rows. Scored on the *same* normal-ops mask as
    # the baseline: re-deriving the mask per variant would compare different
    # populations and understate the penalty.
    from serve import WORST  # noqa: E402  (single source for the policy)
    cost = {}
    for col, worst_level in WORST.items():
        forced = test.copy()
        forced[col] = worst_level
        e = f.decode_prediction(est.predict(f.transform(forced)), forced) - y
        cost[col] = {
            "mae_normal": float(np.abs(e[normal]).mean()),
            "over_quote_min": float(e[normal].mean() - stats["bias_normal"]),
        }
    stats["missing_field_worst_case_cost"] = cost

    (HERE / "error_stats.json").write_text(json.dumps(stats, indent=2))

    print(f"\nheld-out: {len(test)} rows")
    print(f"  MAE all rows      {stats['mae_all']:.3f}")
    print(f"  MAE normal ops    {stats['mae_normal']:.3f}   "
          f"(bias {stats['bias_normal']:+.3f})")
    if inc.any():
        print(f"  incidents         {stats['n_incidents']} rows "
              f"({stats['incident_rate']:.1%}), mean "
              f"{stats['incident_mean_excess']:.1f} min late, "
              f"{stats['incident_share_of_abs_error']:.0%} of all error")
    else:
        print("  incidents         none in this split")
    print(f"  early outliers    {stats['n_early_outliers']}")
    print(f"  band {stats['band_rule']}  covers "
          f"{stats['band_coverage_normal']:.1%} of normal ops")
    if auc is not None:
        print(f"  incident AUC      {auc:.3f} "
              f"[95% CI {auc_lo:.3f}–{auc_hi:.3f}]  "
              f"(shuffled control {auc_shuffled:.3f}, "
              f"{stats['n_incidents_full']} positives)")
    print("\n  worst-case policy: over-quote when a field is omitted:")
    for k, v in cost.items():
        print(f"    {k:26s} MAE {v['mae_normal']:.3f}  "
              f"(over-quote {v['over_quote_min']:+.2f} min)")

    # ---- figure 1: the error fan + the band ------------------------------
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=d[normal], y=err[normal], mode="markers", name="normal operations",
        marker=dict(size=6, color=C["primary"], opacity=0.6)))
    if inc.any():
        fig.add_trace(go.Scatter(
            x=d[inc], y=err[inc], mode="markers", name="incident",
            marker=dict(size=8, color=C["incident"], symbol="x")))
    xs = np.linspace(d.min(), d.max(), 100)
    for sgn, show in ((1, True), (-1, False)):
        fig.add_trace(go.Scatter(
            x=xs, y=sgn * (a * xs + c), mode="lines",
            name=f"shipped band ±({a:.2f}·d+{c:.1f})", legendgroup="band",
            showlegend=show, line=dict(color=C["accent"], width=2, dash="dash")))
    fig.update_layout(
        title="The miss grows with distance — and the band grows with it",
        xaxis_title="distance (km)", yaxis_title="prediction − actual (min)")
    note(fig, "Negative means the model under-predicted, i.e. the delivery took "
              "longer than quoted. The red crosses are the detached incident "
              "population: they sit far outside the band by construction, "
              "because no feature anticipates them.")
    emit(fig, "md_error_fan", height=540)

    # ---- figure 2: MAE and coverage by distance quintile ------------------
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=[f"Q{r['quintile']}<br>≈{r['distance_mid']:.1f} km" for r in by_dist],
        y=[r["mae"] for r in by_dist], name="MAE (normal ops)",
        marker_color=C["primary"]))
    fig.add_trace(go.Scatter(
        x=[f"Q{r['quintile']}<br>≈{r['distance_mid']:.1f} km" for r in by_dist],
        y=[r["coverage"] * 100 for r in by_dist], name="band coverage (%)",
        yaxis="y2", mode="lines+markers",
        line=dict(color=C["accent"], width=2)))
    fig.update_layout(
        title="Error rises with distance; coverage stays flat — which is the point",
        yaxis_title="MAE (min)",
        yaxis2=dict(title="coverage (%)", overlaying="y", side="right",
                    range=[0, 105], showgrid=False))
    note(fig, "A constant-width interval would trade these off — tight and "
              "wrong at long range, or loose and useless at short. Because the "
              "band scales with distance, coverage is flat across the range "
              "while width still shrinks for short trips.")
    emit(fig, "md_error_by_distance", height=520)

    # ---- figure 3: conditions -------------------------------------------
    fig = go.Figure()
    for tag, rows_, col in (("Weather", stats["by_weather"], C["primary"]),
                            ("Traffic", stats["by_traffic"], C["support"])):
        fig.add_trace(go.Bar(
            x=[f"{tag}: {r['level']}" for r in rows_],
            y=[r["mae"] for r in rows_], name=tag, marker_color=col))
    fig.add_hline(y=stats["mae_normal"], line=dict(color=C["accent"],
                                                   width=1.5, dash="dot"))
    fig.update_layout(
        title="No condition is systematically mispredicted",
        yaxis_title="MAE on normal operations (min)")
    note(fig, f"Dotted line is the overall normal-operations MAE "
              f"({stats['mae_normal']:.2f} min). The condition penalties are "
              "flat minute additions the model already carries, so removing "
              "them from the error leaves no residual pattern by level.")
    emit(fig, "md_error_by_condition", height=500)

    print("\n   wrote error_stats.json")


if __name__ == "__main__":
    main()
