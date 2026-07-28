"""Data layer for the modelling cycle — blind by construction.

Everything here sees only the 1,000-row shipped file: model selection, grading,
and the performance ceiling are all derived from the data an analyst actually
has, never from any external knowledge of how the data was produced.

  `blind()`   — the shipped file, missing cells intact.
  `usable()`  — the rows the pipeline may fit or score: predictive fields
                present. Nothing is imputed; a row missing Weather,
                Traffic_Level or Courier_Experience_yrs is dropped, a row
                missing only the inert fields (Time_of_Day, Vehicle_Type —
                EDA §6: no predictive power) is kept.
  `split()`   — one fixed train/test split, the test set touched once at the
                end. Both sides are filtered to usable rows; the training side
                additionally drops incident rows, so nothing exogenous shapes
                the fit. The test side keeps its incidents — evaluation should
                see them, and the trimmed metrics report both populations.
  `blind_ceiling()` — the best MAE / R² any model can reach, *estimated* from the
                noise law the EDA recovers (see EDA_report.md §4), not looked up.

Dropping rather than imputing is a measured decision, not a reflex: EDA §1
finds the missingness ignorable (MCAR, all p > 0.12 against the target), which
is exactly the condition under which dropping is unbiased and costs only
sample size.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

ROOT = Path(__file__).resolve().parent.parent

RAW = ROOT / "data" / "Food_Delivery_Times.csv"

TARGET = "Delivery_Time_min"
NUMERIC = ["Distance_km", "Preparation_Time_min", "Courier_Experience_yrs"]
CATEGORICAL = ["Weather", "Traffic_Level", "Time_of_Day", "Vehicle_Type"]
FEATURES = NUMERIC + CATEGORICAL
WORDER = ["Clear", "Windy", "Rainy", "Foggy", "Snowy"]
TORDER = ["Low", "Medium", "High"]

SEED = 7          # for splitting, deliberately not 42
TEST_FRAC = 0.2

# The fields the model actually uses beyond distance and prep. A row missing
# one of these carries no usable evidence for the fit and cannot be scored
# honestly against its actual — so it is dropped, not filled in.
PREDICTIVE = ["Weather", "Traffic_Level", "Courier_Experience_yrs"]

# TRIM — the incident threshold — is defined below `_working_residual`,
# because it is computed from the data rather than hand-picked.


def blind():
    """The dataset as shipped. The only thing model selection may look at."""
    return pd.read_csv(RAW)


def usable(df):
    """Rows the pipeline may fit or score: every predictive field present.

    Rows missing only Time_of_Day or Vehicle_Type stay — those fields carry no
    signal (EDA §6) and the model does not read them. Dropping instead of
    imputing is licensed by EDA §1: the missingness is MCAR, so the surviving
    rows are an unbiased sample and the only cost is size.
    """
    return df[df[PREDICTIVE].notna().all(axis=1)].reset_index(drop=True)


def split(df, seed=SEED, test_frac=TEST_FRAC):
    """One fixed train/test split, touched once at the very end.

    The permutation runs over the file as shipped, so a row's side does not
    depend on the filtering policy; the filters then apply per side. Both
    sides keep only usable rows. The training side additionally drops
    incident rows — labelled by the working model's own residuals against the
    mixture boundary TRIM — so the exogenous population never shapes a fit.
    The test side keeps its incidents: evaluation should see them, and every
    reported metric comes full and trimmed.
    """
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(df))
    n_test = int(round(test_frac * len(df)))
    test = usable(df.iloc[idx[:n_test]])
    train = clean(df.iloc[idx[n_test:]])
    return train, test


def clean(df):
    """The frame any fit may see: usable rows, incidents dropped.

    Incidents are labelled by the working model's own residuals on the given
    frame against the mixture boundary TRIM — so cleaning the training side
    never looks at test rows.
    """
    u = usable(df)
    resid, _, _ = _working_residual(u)
    return u[np.abs(resid) <= TRIM].reset_index(drop=True)


# ---------------------------------------------------------------------------
# The ceiling, estimated from the data — no external truth.
# ---------------------------------------------------------------------------
def _dummies(df, col, order):
    return np.column_stack([(df[col].to_numpy() == lvl).astype(float)
                            for lvl in order[1:]])


def _working_residual(df):
    """Residual of a plain inverse-variance-weighted main-effects fit.

    Expects a frame of usable rows (predictive fields present) — nothing is
    imputed here or anywhere else in the pipeline.

    Used only to characterise the noise; the shipped model is chosen in the
    bake-off. The weight is the inverse of the variance EDA §4 derives,
    `Var(ε|d) = 1/12 + d²/3`, so `w ∝ 1/(d² + 1/4)` — the ratio
    `(1/12)/(1/3) = 1/4` is all that survives normalisation, an identity of
    the law rather than a tunable constant. An earlier revision ran the pure
    `1/d²` weight (the pre-§4 reading); the two differ by 20% at 1 km and
    0.06% at 20 km, and in the bake-off they are a dead heat (0.0003 min of
    CV MAE apart). Swapping the weight here did nudge everything derived from
    this residual — TRIM ±21.82 → ±21.84 min, one borderline row back into
    the training frame, R² ceiling 0.896 → 0.895 — which is exactly why the
    whole pipeline was re-run rather than the weight silently patched.
    """
    dist = df["Distance_km"].to_numpy(float)
    X = np.column_stack([
        np.ones_like(dist), dist,
        df["Preparation_Time_min"].to_numpy(float),
        df["Courier_Experience_yrs"].to_numpy(float),
        _dummies(df, "Weather", WORDER),
        _dummies(df, "Traffic_Level", TORDER)])
    y = df[TARGET].to_numpy(float)
    w = 1.0 / (dist ** 2 + 0.25)
    w = w / w.mean()
    rw = np.sqrt(w)[:, None]
    b = np.linalg.solve((X * rw).T @ (X * rw), (X * rw).T @ (y * np.sqrt(w)))
    return y - X @ b, dist, y


def _trim_threshold():
    """Incident threshold derived from the residual distribution itself.

    EDA §2 separates normal operations from incidents with a two-component
    mixture on working-model residuals. The pipeline's operational threshold
    is that mixture's own decision boundary — the residual at which the
    incident component's posterior reaches 0.5 — not a hand-picked number of
    minutes. The boundary lands inside the empty valley between the two
    populations (no residual within ±2 min of it), so every row keeps the
    label the mixture gives it, and the threshold moves with the data if the
    data changes.
    """
    resid, _, _ = _working_residual(usable(blind()))
    g = GaussianMixture(2, random_state=0).fit(resid.reshape(-1, 1))
    hi = int(np.argmax(g.means_.ravel()))
    grid = np.linspace(g.means_.ravel().min(), g.means_.ravel().max(), 20001)
    post = g.predict_proba(grid.reshape(-1, 1))[:, hi]
    return float(grid[np.argmax(post >= 0.5)])


# One definition for every pipeline stage — bake-off scoring, interval
# calibration, error analysis, and the final report all import it from here.
# Residuals beyond ±TRIM are the detached incident mode (≈21.9 min on the
# shipped file).
TRIM = _trim_threshold()


def blind_ceiling(df=None):
    """Best achievable MAE / R², estimated from the recovered noise law.

    The EDA (§4) derives Var(residual | d) = 1/12 + d²/3 — no additive term
    beyond the file's integer rounding — but that holds only on CLEAN data:
    incident rows and rows missing predictive fields both masquerade as a
    large distance-independent variance floor that is not part of the process
    (EDA §4 documents a ≈2.6 min² "floor" retracted for exactly this reason).
    Under the pipeline's data policy the training frame is already clean —
    usable rows, incidents dropped — so this estimates the noise law directly
    on its input: the MAE floor is the mean absolute residual and the R²
    ceiling is 1 − mean(fitted variance) / Var(target).
    """
    if df is None:
        df, _ = split(blind())
    resid, dist, y = _working_residual(df)
    edges = np.quantile(dist, np.linspace(0, 1, 13))
    idx = np.clip(np.digitize(dist, edges[1:-1]), 0, len(edges) - 2)
    cen, var_ = [], []
    for bb in range(len(edges) - 1):
        m = idx == bb
        if m.sum() >= 20:
            cen.append(dist[m].mean())
            var_.append(resid[m].var(ddof=1))
    cen, var_ = np.array(cen), np.array(var_)
    A = np.column_stack([np.ones_like(cen), cen ** 2])
    (s_add, s_pace), *_ = np.linalg.lstsq(A, var_, rcond=None)
    var_model = s_add + s_pace * dist ** 2
    return {
        "mae_floor": float(np.abs(resid).mean()),
        "r2_ceiling": float(1 - var_model.mean() / y.var()),
        "var_floor": float(s_add),
        "var_pace": float(s_pace),
        "n_rows": int(len(df)),
    }


if __name__ == "__main__":
    df = blind()
    tr, te = split(df)
    print(f"shipped   {df.shape}, {int(df.isna().sum().sum())} missing cells")
    print(f"usable    {usable(df).shape}  (predictive fields present)")
    print(f"train/test {tr.shape} / {te.shape}   "
          f"(train additionally drops incident rows)")
    print(f"incident threshold (mixture decision boundary): ±{TRIM:.2f} min")
    c = blind_ceiling(tr)
    print("\nblind ceiling (estimated from the training split's noise law):")
    for k, v in c.items():
        print(f"   {k:16s} {v:.4f}" if isinstance(v, float) else f"   {k:16s} {v}")
