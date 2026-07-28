"""Feature construction — the shared contract every candidate model fits on.

Four designs, each a hypothesis the bake-off gets to reject:

  `raw`     every column, one-hot, simple imputation. The default a careful
            analyst would build before looking at anything.
  `pruned`  drops Time_of_Day and Vehicle_Type. EDA says they carry no signal
            (F = 0.37 / 0.59, p = 0.78 / 0.56); this checks that dropping them
            costs nothing.
  `hinge`   pruned + min(experience, 5). EDA found the experience effect is a
            hinge, and no linear term can express one.
  `perkm`   hinge, but the target is time-per-km. Turns the distance-scaled
            noise into constant-variance noise, which is what least squares
            actually assumes.

Nothing is imputed. The data layer drops rows missing a predictive field
(missingness is MCAR — EDA §1 — so dropping is unbiased), and serving
substitutes the worst-case level before this module ever sees the frame. A
NaN in a predictive field here is therefore a pipeline bug, and the featurizer
raises on it rather than quietly filling it: the silent alternative would
score the row as the *baseline* level, which for weather and traffic is the
best case — the exact opposite of the serving policy.
"""

import numpy as np
import pandas as pd

NUMERIC = ["Distance_km", "Preparation_Time_min", "Courier_Experience_yrs"]
CATEGORICAL = ["Weather", "Traffic_Level", "Time_of_Day", "Vehicle_Type"]
KEEP_CAT = ["Weather", "Traffic_Level"]
TARGET = "Delivery_Time_min"

WEATHER_ORDER = ["Clear", "Windy", "Rainy", "Foggy", "Snowy"]
TRAFFIC_ORDER = ["Low", "Medium", "High"]
LEVELS = {
    "Weather": WEATHER_ORDER,
    "Traffic_Level": TRAFFIC_ORDER,
    "Time_of_Day": ["Morning", "Afternoon", "Evening", "Night"],
    "Vehicle_Type": ["Bike", "Scooter", "Car"],
}

DESIGNS = ["raw", "pruned", "hinge", "perkm"]


class Featurizer:
    """Build the design matrix; refuse to guess.

    Deliberately not a sklearn ColumnTransformer: what happens to every column
    has to be visible and assertable. There are no imputation statistics to
    fit — a missing predictive value is rejected, not filled — but the fitted
    column list still comes from train so transform is contract-stable.
    """

    PREDICTIVE_CATS = KEEP_CAT               # weather, traffic — must be present

    def __init__(self, design="hinge"):
        if design not in DESIGNS:
            raise ValueError(f"design must be one of {DESIGNS}")
        self.design = design
        self.cats = CATEGORICAL if design == "raw" else KEEP_CAT
        self.columns_ = None

    def fit(self, df):
        self.columns_ = list(self._build(df).columns)
        return self

    def _check(self, df):
        bad = [c for c in NUMERIC + self.PREDICTIVE_CATS if df[c].isna().any()]
        if bad:
            raise ValueError(
                "missing value(s) in predictive field(s): "
                f"{', '.join(bad)} — the pipeline drops such rows and serving "
                "substitutes the worst case; neither should reach the featurizer")

    def _build(self, df):
        self._check(df)
        out = pd.DataFrame(index=df.index)
        for c in NUMERIC:
            out[c] = df[c].astype(float)
        if self.design in ("hinge", "perkm"):
            out["exp_capped"] = np.minimum(out["Courier_Experience_yrs"], 5)
            out = out.drop(columns=["Courier_Experience_yrs"])
        for c in self.cats:
            # An unrecognised or missing level scores 0 on every dummy, i.e.
            # falls back to the baseline. Only the inert fields (Time_of_Day,
            # Vehicle_Type, in the `raw` design) can reach this state — the
            # predictive fields were checked above.
            for lvl in LEVELS[c][1:]:          # first level is the baseline
                out[f"{c}={lvl}"] = (df[c] == lvl).astype(float)
        return out

    def transform(self, df):
        out = self._build(df)
        if self.columns_ is not None:
            out = out.reindex(columns=self.columns_, fill_value=0.0)
        return out

    def fit_transform(self, df):
        return self.fit(df).transform(df)

    # The `perkm` design predicts a rate, so the target and the prediction
    # both need converting. Kept here so no caller has to remember.
    def encode_target(self, df):
        y = df[TARGET].to_numpy(float)
        if self.design == "perkm":
            return y / df["Distance_km"].to_numpy(float)
        return y

    def decode_prediction(self, pred, df):
        if self.design == "perkm":
            return np.asarray(pred) * df["Distance_km"].to_numpy(float)
        return np.asarray(pred)


def make(design, train, test=None):
    """Convenience: featurize a train/test pair without leaking."""
    f = Featurizer(design).fit(train)
    Xtr, ytr = f.transform(train), f.encode_target(train)
    if test is None:
        return f, Xtr, ytr
    return f, Xtr, ytr, f.transform(test), f.encode_target(test)


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from data import blind, split

    tr, te = split(blind())
    for d in DESIGNS:
        f, X, y = make(d, tr)
        print(f"  {d:8s} {X.shape[1]:2d} columns   target mean {y.mean():7.3f}")
        print(f"           {', '.join(X.columns)}")
