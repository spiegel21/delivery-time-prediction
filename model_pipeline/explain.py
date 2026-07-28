"""Explainability for the shipped model — coefficients, permutation, SHAP.

Three views of the same fitted object, deliberately in increasing order of
machinery, because the interesting result is that they agree:

  1. **Native coefficients.** The shipped model is linear, so its parameters
     *are* the explanation, already in minutes. Nothing needs approximating.
  2. **Permutation importance.** Model-agnostic, measured on held-out rows:
     how much worse does the error get if this column is shuffled?
  3. **SHAP.** Per-prediction attribution, for answering "why *this* ETA?".

For a linear model SHAP has a closed form — `coef_j · (x_j − E[x_j])` — so (3)
is checked against that identity rather than trusted. A disagreement would mean
the explainer was misconfigured, which is the usual way SHAP misleads.

    python model_pipeline/explain.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.base import clone

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE / "candidates"))
from data import TARGET, TRIM, blind, split  # noqa: E402
from features import Featurizer  # noqa: E402
from eda_derived import CANDIDATES as EDA_CANDIDATES  # noqa: E402
from viz.theme import C, emit, note  # noqa: E402

WINNER = "paceweighted_ols_w1/(d2+1/4)"
DESIGN = "hinge"
N_REPEATS = 30
SEED = 3

PRETTY = {
    "Distance_km": "Distance (per km)",
    "Preparation_Time_min": "Prep time (per min)",
    "exp_capped": "Courier experience (per yr, capped at 5)",
    "Weather=Windy": "Weather: Windy",
    "Weather=Rainy": "Weather: Rainy",
    "Weather=Foggy": "Weather: Foggy",
    "Weather=Snowy": "Weather: Snowy",
    "Traffic_Level=Medium": "Traffic: Medium",
    "Traffic_Level=High": "Traffic: High",
}


def fit_shipped():
    train, test = split(blind())
    f = Featurizer(DESIGN).fit(train)
    est = clone(EDA_CANDIDATES[WINNER]).fit(f.transform(train),
                                            f.encode_target(train))
    return f, est, train, test


def errors_of(est, f, df):
    return f.decode_prediction(est.predict(f.transform(df)), df) \
        - df[TARGET].to_numpy(float)


def permutation_importance(est, f, test):
    """Shuffle one column at a time; report the MAE it was holding down.

    The normal-operations subset is fixed **once**, from the unpermuted
    errors, and every permuted score is then averaged over those same rows.
    Re-deriving the |err| <= TRIM mask after each shuffle would quietly delete
    exactly the rows the shuffle broke — the stronger the feature, the more
    rows vanish — so importance would shrink with feature strength. Measured,
    that understated distance by a factor of 2.7 and reordered the chart.
    """
    rng = np.random.RandomState(SEED)
    base_err = errors_of(est, f, test)
    keep = np.abs(base_err) <= TRIM          # frozen reference population
    base = float(np.abs(base_err[keep]).mean())

    X = f.transform(test)
    y = test[TARGET].to_numpy(float)
    out = {}
    for col in X.columns:
        deltas = []
        for _ in range(N_REPEATS):
            Xp = X.copy()
            Xp[col] = rng.permutation(Xp[col].to_numpy())
            err = f.decode_prediction(est.predict(Xp), test) - y
            deltas.append(np.abs(err[keep]).mean() - base)
        out[col] = {"mean": float(np.mean(deltas)), "sd": float(np.std(deltas))}
    return base, out


def shap_values(est, f, train, test):
    """SHAP attributions, verified against the linear closed form."""
    Xtr, Xte = f.transform(train), f.transform(test)
    coef = est.model_.coef_
    baseline = Xtr.to_numpy(float).mean(axis=0)
    exact = (Xte.to_numpy(float) - baseline) * coef      # closed form

    checked, max_gap = False, None
    try:
        import shap
        # The background set defines E[x], and therefore the zero point of every
        # attribution. shap's masker subsamples to 100 rows by default, which
        # silently shifts that baseline — enough to move an attribution by over
        # a minute here. Hand it the whole training split so the comparison is
        # against the same expectation the closed form uses.
        masker = shap.maskers.Independent(Xtr.to_numpy(float),
                                          max_samples=len(Xtr))
        expl = shap.LinearExplainer((coef, est.model_.intercept_), masker)
        got = np.asarray(expl.shap_values(Xte.to_numpy(float)))
        max_gap = float(np.abs(got - exact).max())
        checked = True
    except Exception as exc:                     # shap absent or API drift
        print(f"   (shap unavailable, using the closed form only: {exc})")
    return exact, checked, max_gap


def main():
    f, est, train, test = fit_shipped()
    cols = list(f.transform(train).columns)
    coef = est.model_.coef_
    intercept = float(est.model_.intercept_)

    base, perm = permutation_importance(est, f, test)
    shap_te, shap_checked, shap_gap = shap_values(est, f, train, test)

    stats = {
        "model": WINNER,
        "design": DESIGN,
        "intercept_min": intercept,
        "coefficients": {c: float(v) for c, v in zip(cols, coef)},
        "baseline_mae_normal": base,
        "permutation": perm,
        "shap_mean_abs": {c: float(np.abs(shap_te[:, i]).mean())
                          for i, c in enumerate(cols)},
        "shap_matches_closed_form": shap_checked,
        "shap_max_abs_gap": shap_gap,
        "n_test": int(len(test)),
    }
    (HERE / "explain_stats.json").write_text(json.dumps(stats, indent=2))

    print(f"\nshipped model: {WINNER}   intercept {intercept:.2f} min")
    print(f"held-out MAE (normal ops): {base:.3f} min\n")
    print(f"{'feature':44s} {'coef':>9s} {'perm ΔMAE':>11s} {'mean|SHAP|':>11s}")
    for i, c in enumerate(cols):
        print(f"  {PRETTY.get(c, c):42s} {coef[i]:9.3f} "
              f"{perm[c]['mean']:11.3f} {np.abs(shap_te[:, i]).mean():11.3f}")
    if shap_checked:
        verdict = ("agrees with" if shap_gap < 1e-6 else
                   "DISAGREES with")
        print(f"\nSHAP {verdict} coef·(x−x̄) to {shap_gap:.2e} min", end="")
        print(" — the attribution is exact, not approximate."
              if shap_gap < 1e-6 else
              " — check the background set before trusting these values.")

    # ---- figure 1: the coefficients, in minutes -------------------------
    order = np.argsort(np.abs(coef))
    fig = go.Figure(go.Bar(
        x=coef[order], y=[PRETTY.get(cols[i], cols[i]) for i in order],
        orientation="h",
        marker_color=[C["primary"] if coef[i] >= 0 else C["positive"]
                      for i in order]))
    fig.update_layout(
        title="The model is its own explanation: every weight is already in minutes",
        xaxis_title="effect on predicted delivery time (minutes)")
    note(fig, "Distance and prep time are rates (per km, per minute); the "
              "condition terms are flat penalties against the Clear/Low "
              "baseline. Green is the one effect that removes time: experience.")
    emit(fig, "md_explain_coefficients", height=520)

    # ---- figure 2: permutation importance --------------------------------
    means = np.array([perm[c]["mean"] for c in cols])
    sds = np.array([perm[c]["sd"] for c in cols])
    o = np.argsort(means)
    fig = go.Figure(go.Bar(
        x=means[o], y=[PRETTY.get(cols[i], cols[i]) for i in o], orientation="h",
        error_x=dict(type="data", array=sds[o], color=C["muted"], thickness=1),
        marker_color=C["primary"]))
    fig.update_layout(
        title="Permutation importance agrees with the coefficients",
        xaxis_title=f"increase in held-out MAE when shuffled (min), "
                    f"{N_REPEATS} repeats")
    note(fig, f"Baseline held-out MAE is {base:.2f} min on normal operations. "
              "Distance dominates because it is both a large coefficient and "
              "the widest-ranging column; the condition dummies move the score "
              "by tenths of a minute each.")
    emit(fig, "md_explain_permutation", height=520)

    # ---- figure 3: SHAP, distance-coloured -------------------------------
    fig = go.Figure()
    d = test["Distance_km"].to_numpy(float)
    for i in np.argsort(np.abs(shap_te).mean(axis=0)):
        fig.add_trace(go.Box(
            x=shap_te[:, i], name=PRETTY.get(cols[i], cols[i]),
            orientation="h", boxpoints="all", jitter=0.4, pointpos=0,
            marker=dict(size=3, color=C["support"], opacity=0.45),
            line=dict(color=C["primary"]), fillcolor="rgba(0,0,0,0)",
            showlegend=False))
    fig.update_layout(
        title="Per-prediction attribution: what moved <i>this</i> ETA",
        xaxis_title="SHAP value — minutes added or removed vs the average delivery")
    note(fig, "Each point is one held-out delivery. Distance produces a wide "
              "two-sided spread because it is continuous; the condition terms "
              "are two-valued — a delivery either pays the penalty or does not.")
    emit(fig, "md_explain_shap", height=560)

    print("\n   wrote explain_stats.json")


if __name__ == "__main__":
    main()
