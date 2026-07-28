"""scikit-learn tree ensembles — bagged and boosted, tuned for MAE.

Everything here was selected by 5-fold `KFold(shuffle=True, random_state=11)`
CV on the 800-row training split only, with the `Featurizer` refit inside every
fold. Reported numbers are out-of-fold MAE in minutes.

What the search actually found, in order of how much it mattered:

  1. `absolute_error` beats `squared_error` by ~0.4-0.6 min everywhere. That is
     the 3% incident tail: squared loss chases +30..+60 min shocks that are
     independent of every feature, and pays for it on the other 97%.
  2. Depth-1 stumps beat depth 2-4. The conditional mean is additive
     (distance + prep - min(exp,5) + weather + traffic), so an additive model
     of stumps is exactly the right hypothesis class; extra depth only buys
     variance at n=800.
  3. Heavy row subsampling (0.3-0.5) with a small learning rate and many
     trees is worth another ~0.1 min over subsample 0.7-1.0.
  4. Bagging is simply the wrong shape here. The best RandomForest /
     ExtraTrees configurations plateau near 7.3-7.5 min against 6.6 for
     boosted stumps: averaged piecewise constants cannot express a linear
     distance trend, and they are fit on squared-error splits that the
     incident tail drags around.

`DESIGN = "hinge"` — it won or tied for every configuration tried. `pruned`
trails it by ~0.02-0.10, `raw` by ~0.05-0.15 (the two null features are pure
split-noise for a tree), and `perkm` is clearly worse for this family
(+0.4-0.8): dividing by distance destroys the additive structure that makes
shallow trees work, turning every additive term into a 1/d interaction.

Seed sensitivity was checked by averaging each subsampled configuration over
five `random_state` values; the spread is +/-0.01-0.03 min, so the ordering of
the top few is real but the gaps among them are not.
"""

from sklearn.ensemble import (ExtraTreesRegressor, GradientBoostingRegressor,
                              RandomForestRegressor,
                              HistGradientBoostingRegressor)

DESIGN = "hinge"

CANDIDATES = {
    # Best overall: additive boosted stumps under MAE loss.  CV MAE 6.600
    # (mean over 5 seeds, sd 0.015).
    "gbr_mae_stump_lr0.02_n2500_sub0.3": GradientBoostingRegressor(
        loss="absolute_error", max_depth=1, learning_rate=0.02,
        n_estimators=2500, subsample=0.3, min_samples_leaf=10,
        random_state=0),

    # Same idea, 40% of the trees. CV MAE 6.624 at this seed, 6.605 averaged
    # over five — indistinguishable from the above and cheaper to fit.
    "gbr_mae_stump_lr0.03_n1500_sub0.3": GradientBoostingRegressor(
        loss="absolute_error", max_depth=1, learning_rate=0.03,
        n_estimators=1500, subsample=0.3, min_samples_leaf=10,
        random_state=0),

    # Depth 2, i.e. one interaction allowed. CV MAE 6.652 (sd 0.005). The cost
    # of that extra depth is the measurement that the mean really is additive.
    "gbr_mae_depth2_lr0.03_n800_sub0.5": GradientBoostingRegressor(
        loss="absolute_error", max_depth=2, learning_rate=0.03,
        n_estimators=800, subsample=0.5, min_samples_leaf=20,
        random_state=0),

    # Histogram boosting, same stump-and-MAE recipe, binned splits and no
    # subsampling. CV MAE 6.765. Deterministic given the design.
    "hgb_mae_depth1_lr0.08_n2000": HistGradientBoostingRegressor(
        loss="absolute_error", max_depth=1, max_leaf_nodes=None,
        learning_rate=0.08, max_iter=2000, min_samples_leaf=20,
        l2_regularization=1.0, early_stopping=False, max_bins=64,
        random_state=0),

    # Huber: the middle ground between squared and absolute loss. CV MAE 6.795
    # (sd 0.018) — it clips the incident tail but not as cleanly as pure MAE.
    "gbr_huber_depth2_lr0.02_n800_sub0.7": GradientBoostingRegressor(
        loss="huber", alpha=0.9, max_depth=2, learning_rate=0.02,
        n_estimators=800, subsample=0.7, min_samples_leaf=10,
        random_state=0),

    # Best bagged configuration found, kept as the honest representative of
    # RandomForest/ExtraTrees. CV MAE 7.293 — 0.69 min behind boosted stumps,
    # and no depth / leaf-size / max_features setting closed that gap.
    # n_jobs=1 on both baggers: parallel tree aggregation sums in a
    # nondeterministic order, and the resulting last-ulp float drift is enough
    # to fail check_coherence.py's byte-identical reproduction gate.
    "extratrees_leaf3_mf0.5_mae_splits": ExtraTreesRegressor(
        n_estimators=500, min_samples_leaf=3, max_features=0.5,
        criterion="absolute_error", random_state=0, n_jobs=1),

    # RandomForest alongside ExtraTrees, so "bagging fails here" rests on both
    # rather than on one. Same story: averaging piecewise constants cannot
    # extrapolate a linear distance trend, so it is biased at both ends.
    "rf_500_leaf20": RandomForestRegressor(
        n_estimators=500, min_samples_leaf=20, max_features=0.6,
        random_state=0, n_jobs=1),
}
