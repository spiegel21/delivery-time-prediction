"""LightGBM shortlist — and the honest verdict that it is the wrong tool here.

The EDA finds the conditional mean is additive and near-linear — a distance term
plus flat prep/experience/condition offsets (see EDA.md §2–6). Axis-aligned splits
have to approximate the distance term with a staircase, and with only 800 rows
each step is paid for in variance. Every plain-tree configuration tried lost to a
median (L1) linear regression by 0.2-0.6 min of CV MAE.

Three levers recovered most of that gap, and all three work by making the booster
*less* of a tree:

  linear_tree=True      linear models in the leaves, so the distance term is fit
                        rather than stepped. This is the single biggest win.
  num_leaves=2          stumps. Deeper trees only bought interactions the EDA
                        found no evidence for.
  monotone_constraints  every feature's true effect has a known sign. Free prior,
                        and it is the only reason huber/fair (which do not have an
                        exact median objective) stay competitive.

  objective             `l1` is the right loss for the 3% unpredictable +30..60
                        incident tail, but LightGBM forbids it alongside both
                        linear_tree and monotone_constraints. `fair` and a
                        wide-delta `huber` are the usable robust stand-ins; plain
                        `l2` is dragged visibly by the tail (CV MAE ~7.04).

DESIGN = "hinge": `pruned` is consistently ~0.02-0.05 worse and `perkm` is a
disaster for this family (best ~7.35) — dividing by distance makes the short-trip
rows enormous in rate space and the target stops being additive.

monotone_constraints is positional and assumes the `hinge` column order
[Distance_km, Preparation_Time_min, exp_capped, Weather=Windy, Weather=Rainy,
 Weather=Foggy, Weather=Snowy, Traffic_Level=Medium, Traffic_Level=High].

Measured 5-fold CV MAE on the 800-row training split (KFold shuffle, seed 11),
featurizer refit inside every fold:

    lineartree_fair10_mono_lr0.01   6.430
    lineartree_huber16_mono_lr0.04  6.431
    lineartree_fair5_mono_lr0.02    6.437
    trees_l1_leaves4_depth2         6.632
    trees_huber_mono_depth3         6.649

Reference on the identical folds: L1 (median) linear regression 6.395,
OLS 6.547. LightGBM does not beat the linear model here.
"""

from lightgbm import LGBMRegressor

DESIGN = "hinge"

# True sign of every effect: distance/prep/weather/traffic up, capped experience down.
MONO = [1, 1, -1, 1, 1, 1, 1, 1, 1]

_LINEAR_LEAF = dict(
    linear_tree=True,
    linear_lambda=50.0,
    monotone_constraints=MONO,
    extra_trees=True,
    num_leaves=2,
    max_depth=-1,
    min_child_samples=40,
    subsample=1.0,
    colsample_bytree=0.5,
    reg_lambda=1.0,
    verbose=-1,
    n_jobs=1,
    random_state=0,
)

CANDIDATES = {
    # Best measured. Boosted linear stumps under the true monotonicity prior.
    "lgbm_lineartree_fair10_mono_lr0.01": LGBMRegressor(
        objective="fair", fair_c=10.0,
        learning_rate=0.01, n_estimators=4000, **_LINEAR_LEAF),

    # Same idea, huber with a deliberately wide delta (16 min) so the incident
    # tail sits outside the quadratic region. Ten times cheaper to fit.
    "lgbm_lineartree_huber16_mono_lr0.04": LGBMRegressor(
        objective="huber", alpha=16.0,
        learning_rate=0.04, n_estimators=1200, **_LINEAR_LEAF),

    # Tighter fair_c and a middle learning rate — a robustness check that the
    # top score is not a single lucky corner of the grid.
    "lgbm_lineartree_fair5_mono_lr0.02": LGBMRegressor(
        objective="fair", fair_c=5.0,
        learning_rate=0.02, n_estimators=2000, **_LINEAR_LEAF),

    # Best *plain* tree booster found: true MAE objective, shallow, heavily
    # regularised. Included as the honest cost of piecewise-constant leaves.
    "lgbm_trees_l1_leaves4_depth2": LGBMRegressor(
        objective="l1", num_leaves=4, max_depth=2,
        learning_rate=0.03, n_estimators=1200, min_child_samples=50,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        reg_lambda=1.0, verbose=-1, n_jobs=1, random_state=0),

    # Plain trees with the monotone prior and a robust loss — shows the prior
    # alone does not rescue constant leaves.
    "lgbm_trees_huber_mono_depth3": LGBMRegressor(
        objective="huber", alpha=5.0, num_leaves=8, max_depth=3,
        learning_rate=0.02, n_estimators=2000, min_child_samples=30,
        monotone_constraints=MONO, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.8, reg_lambda=1.0, verbose=-1, n_jobs=1,
        random_state=0),
}
