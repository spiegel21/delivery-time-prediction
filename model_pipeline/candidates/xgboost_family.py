"""XGBoost candidates.

DESIGN = "hinge". Measured, not assumed: with everything else held fixed,
5-fold CV MAE on the 800-row train split was hinge 6.73 < pruned 6.78 <
raw 6.80 < perkm 7.15. `perkm` is clearly worst here — dividing by distance
turns the target into a rate whose tree structure the booster has to relearn,
and the decode multiplies fitted error back up by distance.

What the tuning actually found:

  * `objective="reg:absoluteerror"` beats `reg:squarederror` by ~0.25 MAE at
    every depth. That is the 3% incident tail: L2 chases it, L1 ignores it.
    `reg:pseudohubererror` diverged (MAE in the tens of thousands) and is not
    shortlisted.
  * Shallower is monotonically better: depth 1 < 2 < 3 < 4. Depth-1 stumps make
    the booster a purely additive model, which is exactly the shape of the
    truth (distance + prep - min(exp,5) + weather + traffic, no interactions).
    Every unit of depth spends capacity on interactions that are not there.
  * Heavy row subsampling (0.4) and large `max_bin` (512) help: fine bins let
    the stump staircase track the linear distance term, subsampling controls
    the variance that costs.
  * Monotone constraints (distance/prep/weather/traffic up, experience down)
    were tried and *hurt* (6.84 vs 6.54); they are not used.

Honest bottom line: the best XGBoost configuration here is 6.54 CV MAE, and a
plain HuberRegressor on the same `hinge` design scores 6.39 (Ridge 6.54,
QuantileRegressor 6.40). The generating process is additive and linear in
distance; a staircase of stumps can only approximate a straight line, so this
family pays a step-approximation tax it can never recover. XGBoost is the wrong
tool for this data, and these entries are here as a calibrated loser.
"""

from xgboost import XGBRegressor

DESIGN = "hinge"

_BASE = dict(
    objective="reg:absoluteerror",
    tree_method="hist",
    n_jobs=4,
    verbosity=0,
    random_state=0,
)

CANDIDATES = {
    # Best measured configuration. Additive stumps, L1 loss, fine bins.
    "xgb_stump_mae_lr0.02_n3000": XGBRegressor(
        max_depth=1, learning_rate=0.02, n_estimators=3000,
        min_child_weight=20, subsample=0.4, colsample_bytree=1.0,
        reg_lambda=20.0, reg_alpha=0.5, max_bin=512, **_BASE,
    ),
    # Same shape, 2.5x cheaper; within noise of the best.
    "xgb_stump_mae_lr0.05_n1200": XGBRegressor(
        max_depth=1, learning_rate=0.05, n_estimators=1200,
        min_child_weight=20, subsample=0.4, colsample_bytree=1.0,
        reg_lambda=20.0, reg_alpha=0.5, max_bin=512, **_BASE,
    ),
    # Unregularised stumps — checks that the L1/L2 penalties are doing work.
    "xgb_stump_mae_noreg_lr0.03": XGBRegressor(
        max_depth=1, learning_rate=0.03, n_estimators=2000,
        min_child_weight=10, subsample=0.4, colsample_bytree=1.0,
        reg_lambda=0.0, reg_alpha=0.0, max_bin=512, **_BASE,
    ),
    # One depth-2 entry: the cheapest model that can express an interaction.
    # It is worse, which is itself the finding.
    "xgb_depth2_mae_lr0.02_n3000": XGBRegressor(
        max_depth=2, learning_rate=0.02, n_estimators=3000,
        min_child_weight=20, subsample=0.4, colsample_bytree=1.0,
        reg_lambda=20.0, reg_alpha=0.5, max_bin=512, **_BASE,
    ),
    # Best squared-error configuration, for the objective contrast.
    "xgb_stump_l2_lr0.03_n1200": XGBRegressor(
        max_depth=1, learning_rate=0.03, n_estimators=1200,
        min_child_weight=20, subsample=0.4, colsample_bytree=1.0,
        reg_lambda=20.0, reg_alpha=0.5, max_bin=512,
        tree_method="hist", n_jobs=4, verbosity=0, random_state=0,
        objective="reg:squarederror",
    ),
}
