"""Train, evaluate and persist the selected model; draw the ranking figure.

Selection happened in `bakeoff.py`. This file does the things you do once you
have decided: fit on everything, check it against the ceiling, save an
artifact with enough metadata to audit it later, and plot the comparison.

    python model_pipeline/final_model.py
"""

import json
import pickle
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
from data import TARGET, blind, blind_ceiling, clean, split  # noqa: E402
from features import Featurizer  # noqa: E402
from intervals import COVER, TRIM, envelope  # noqa: E402
from eda_derived import CANDIDATES as EDA_CANDIDATES  # noqa: E402
from viz.theme import C, emit, note  # noqa: E402

WINNER = "paceweighted_ols_w1/(d2+1/4)"
DESIGN = "hinge"
CAL_FRAC = 0.35           # held back from train to calibrate the band
CAL_SEED = 5

FAMILY_LABEL = {
    "eda_derived": "EDA-derived (weighted linear)",
    "linear": "linear / GLS",
    "robust_quantile": "robust & quantile",
    "neural_kernel": "neural & kernel",
    "lightgbm_family": "LightGBM",
    "xgboost_family": "XGBoost",
    "catboost_family": "CatBoost",
    "design_sweep": "linear / GLS",
    "sklearn_trees": "sklearn trees",
}


def calibrate_band(train, est):
    """The ±(a·d + c) band the shipped estimator earns, on data it never fit.

    `intervals.py` chose the *shape* of the rule; this fits its two constants
    for the model actually being shipped, on a slice of train held back from
    the fit. The calibration rows are clean by construction — the data layer
    admits only usable rows into train and drops its incidents — so the
    envelope reads pure pace noise; the TRIM guard stays as a backstop only.
    """
    rng = np.random.RandomState(CAL_SEED)
    idx = rng.permutation(len(train))
    n_cal = int(round(CAL_FRAC * len(train)))
    cal, fit = train.iloc[idx[:n_cal]], train.iloc[idx[n_cal:]]

    f = Featurizer(DESIGN).fit(fit)
    m = clone(est).fit(f.transform(fit), f.encode_target(fit))
    resid = (cal[TARGET].to_numpy(float)
             - f.decode_prediction(m.predict(f.transform(cal)), cal))
    d = cal["Distance_km"].to_numpy(float)
    keep = np.abs(resid) <= TRIM
    a, c = envelope(d[keep], np.abs(resid[keep]))
    # The shipped model is refit on more data than this, so its residuals are
    # slightly tighter and the band is conservative rather than exact. Record
    # what it was actually calibrated on so that is auditable.
    return a, c, int(len(fit)), int(keep.sum())


def main():
    df = blind()
    train, test = split(df)
    ceil = blind_ceiling(train)

    est = EDA_CANDIDATES[WINNER]
    f = Featurizer(DESIGN).fit(train)
    model = clone(est).fit(f.transform(train), f.encode_target(train))

    pred_te = f.decode_prediction(model.predict(f.transform(test)), test)
    yt = test[TARGET].to_numpy(float)
    err = pred_te - yt
    # the ceiling is a normal-operations number, so the comparable test figure
    # excludes the incident-sized misses (a separate, unpredictable population).
    normal = np.abs(err) <= TRIM

    report = {
        "model": WINNER,
        "design": DESIGN,
        "n_train": int(len(train)),
        "test_mae": float(np.abs(err).mean()),
        "test_rmse": float(np.sqrt((err ** 2).mean())),
        "test_mae_normal": float(np.abs(err[normal]).mean()),
        "mae_floor": ceil["mae_floor"],
        "r2_ceiling": ceil["r2_ceiling"],
    }
    report["over_floor"] = report["test_mae_normal"] - report["mae_floor"]
    report["pct_of_floor"] = 100 * report["mae_floor"] / report["test_mae_normal"]
    yt_n = yt[normal]
    report["test_r2_normal"] = float(
        1 - (err[normal] ** 2).sum() / ((yt_n - yt_n.mean()) ** 2).sum())
    report["pct_of_r2_ceiling"] = 100 * report["test_r2_normal"] / ceil["r2_ceiling"]

    # The shipped product is a range, not a point: calibrate the band on train,
    # then check its coverage once on the same held-out test rows.
    band_a, band_c, band_n_fit, band_n_cal = calibrate_band(train, est)
    half = band_a * test["Distance_km"].to_numpy(float) + band_c
    report["band_a"] = band_a
    report["band_c"] = band_c
    report["band_coverage_normal"] = float(
        (np.abs(err[normal]) <= half[normal]).mean())
    report["band_mean_width"] = float(2 * half.mean())

    print(f"\nfinal model: {WINNER}  (design: {DESIGN})\n")
    for k, v in report.items():
        print(f"   {k:24s} {v:.4f}" if isinstance(v, float) else
              f"   {k:24s} {v}")
    print(f"\n   interval: ±({band_a:.2f}·d + {band_c:.1f}) min, covering "
          f"{report['band_coverage_normal']:.1%} of normal test deliveries")

    # Refit on every clean row for the shipped artifact — selection is done,
    # so there is no longer a reason to hold data back. "Clean" is the same
    # policy every fit lives under: usable rows, incidents dropped.
    df_fit = clean(df)
    f_all = Featurizer(DESIGN).fit(df_fit)
    final = clone(est).fit(f_all.transform(df_fit), f_all.encode_target(df_fit))
    art = {"model": final, "featurizer": f_all, "design": DESIGN,
           "name": WINNER, "report": report,
           "interval": {"a": band_a, "c": band_c, "cover": COVER,
                        "calibrated_on_rows": band_n_cal,
                        "calibration_model_fit_rows": band_n_fit},
           "trained_on": int(len(df_fit))}
    with open(HERE / "final_model.pkl", "wb") as fh:
        pickle.dump(art, fh)
    (HERE / "final_report.json").write_text(json.dumps(report, indent=2))
    print(f"\n   wrote final_model.pkl and final_report.json")

    # Ranking figure, grouped by family so the pattern is legible.
    path = HERE / "bakeoff_results.csv"
    if not path.exists():
        print("   (no bakeoff_results.csv — run bakeoff.py for the figure)")
        return
    res = pd.read_csv(path)
    res["family"] = res["src"].str.replace(".py", "", regex=False).map(
        lambda s: FAMILY_LABEL.get(s, s))
    order = (res.groupby("family")["cv_mae_trim"].min()
             .sort_values().index.tolist())
    fig = go.Figure()
    for fam in order:
        sub = res[res["family"] == fam]
        fig.add_trace(go.Box(
            y=sub["cv_mae_trim"], name=fam, boxpoints="all", jitter=0.5,
            pointpos=0, marker=dict(size=6),
            line=dict(color=C["primary"] if "EDA" in fam else C["neutral"]),
            fillcolor="rgba(0,0,0,0)"))
    fig.add_hline(y=ceil["mae_floor"],
                  line=dict(color=C["accent"], width=1.5, dash="dot"))
    fig.add_annotation(x=0, xref="paper", y=ceil["mae_floor"], xanchor="left",
                       yanchor="bottom", showarrow=False,
                       text="≈ noise-law MAE floor", font=dict(color=C["accent"]))
    fig.update_layout(title="EDA-derived linear models win; trees lose, bagged "
                            "trees worst",
                      yaxis_title="trimmed CV MAE on the training split (min)",
                      showlegend=False,
                      xaxis=dict(tickangle=-25, automargin=True),
                      margin=dict(b=140))
    emit(fig, "md_model_ranking", height=520)


if __name__ == "__main__":
    main()
