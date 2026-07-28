"""CatBoost shortlist.

Tuned with 5-fold KFold(shuffle=True, random_state=11) on the 800-row training
split only, Featurizer refit inside every fold, scored as MAE in minutes
(decoded back to the original scale). Every number below is the mean over three
CatBoost seeds, so the ranking is not a one-seed accident.

What the search actually found:

  design    `hinge` wins. Averaged over losses and depths it beats `pruned` by
            ~0.03 min and `raw` by ~0.06; `perkm` is clearly worst (+0.35),
            because dividing by distance destroys the additive structure the
            trees are trying to recover and inflates errors on short trips.

  loss      `MAE` beats `RMSE` by ~0.30 min at matched settings (6.61 vs 6.92).
            The 3% incident tail is exactly what squared loss chases, so this is
            the expected direction, just larger than usual. `Huber:delta=5` sits
            between the two (6.66) and is kept as a hedge.

  capacity  Tiny. depth=2 is the optimum; depth=1 loses ~0.05, depth=3 loses
            ~0.08, depth=6 loses ~0.30. `Lossguide` growth is worse still
            (6.88). The generating process is additive in distance, prep time,
            weather, traffic and capped experience, so nearly all the depth a
            tree ensemble could spend goes on interactions that do not exist.

  l2        Almost flat between 1 and 30; 10 is marginally best.

Honest verdict: this family is the wrong tool here. On the identical CV harness
and the identical `hinge` design, a plain HuberRegressor scores 6.391 and an L1
QuantileRegressor 6.395 — 0.20 min better than the best CatBoost here (6.588),
and OLS (6.547) also beats it. The response is linear-plus-additive with
heteroscedastic noise; boosted trees pay a staircase-approximation penalty on
`Distance_km` that they cannot earn back, because there are no interactions to
find. These configs are included as the strongest available representatives of
the family, not because the family deserves to win.
"""

from catboost import CatBoostRegressor

DESIGN = "hinge"

_BASE = dict(
    verbose=0,
    allow_writing_files=False,
    random_seed=0,
)

CANDIDATES = {
    # Best measured: 6.588 CV MAE. Slow learning, shallow trees, plus row and
    # column subsampling, which is what finally bought the last 0.015.
    "cb_mae_d2_lr0.02_it2500_l2_10_sub0.8": CatBoostRegressor(
        loss_function="MAE", depth=2, learning_rate=0.02, iterations=2500,
        l2_leaf_reg=10.0, bootstrap_type="Bernoulli", subsample=0.8, rsm=0.8,
        **_BASE),

    # 6.603, no subsampling — the plain, fully deterministic version of the
    # above, and a cheaper fit.
    "cb_mae_d2_lr0.03_it1500_l2_10": CatBoostRegressor(
        loss_function="MAE", depth=2, learning_rate=0.03, iterations=1500,
        l2_leaf_reg=10.0, **_BASE),

    # 6.613, the fast setting: 1000 trees at lr 0.05, within noise of the best.
    "cb_mae_d2_lr0.05_it1000_l2_10": CatBoostRegressor(
        loss_function="MAE", depth=2, learning_rate=0.05, iterations=1000,
        l2_leaf_reg=10.0, **_BASE),

    # 6.654. depth=1 is a pure additive model, which matches the true structure
    # exactly; it loses only ~0.05 despite having no interaction capacity at
    # all — direct evidence there is nothing interactive to learn.
    "cb_mae_d1_lr0.1_it1000_l2_3": CatBoostRegressor(
        loss_function="MAE", depth=1, learning_rate=0.1, iterations=1000,
        l2_leaf_reg=3.0, **_BASE),

    # 6.662. Huber hedge: robust to the incident tail but still smooth, in case
    # the held-out 200 rows draw an unusually mild tail.
    "cb_huber5_d2_lr0.05_it1000_l2_10": CatBoostRegressor(
        loss_function="Huber:delta=5", depth=2, learning_rate=0.05,
        iterations=1000, l2_leaf_reg=10.0, **_BASE),
}
