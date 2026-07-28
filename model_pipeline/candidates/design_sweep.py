"""Feature-design ablation: one estimator, four designs.

This file is not a new algorithm. It holds the estimator fixed — a scaled
`HuberRegressor`, which is the right simple learner here because the ~3% of
rows carrying a +30..+60 min incident delay are unpredictable in principle and
squared loss chases them — and varies only the feature design, so any gain is
attributable to features rather than to the model.

Measured 5-fold CV MAE on the 800-row training split
(`KFold(shuffle=True, random_state=11)`, featurizer refit inside every fold),
HuberRegressor(epsilon=1.35, alpha=1e-4) on standardized columns:

    design    cv_mae (seed 11)    mean over 8 CV seeds (sd)
    raw           6.4367            6.3842  (0.027)
    pruned        6.4038            6.3724  (0.021)
    hinge         6.3911            6.3534  (0.024)
    perkm        12.6266           12.6925  (0.059)

Three readings:

1.  The ordering raw > pruned > hinge is stable across all 8 CV seeds, so the
    two EDA findings point the right way — but the whole span is 0.05 min.
    A paired Wilcoxon on the out-of-fold absolute errors puts raw vs hinge at
    p = 0.26 and pruned vs hinge at p = 0.66. The hinge and the pruning are
    free (fewer columns, no cost), not valuable. Take them for parsimony, not
    for accuracy.

2.  `perkm` is a disaster for a linear model, and predictably so. The target
    becomes y/d = pace + (4.5 + prep + weather + traffic - min(exp,5))/d.
    Everything except `pace` acquires a 1/d factor, and the design matrix still
    holds those terms untransformed, so no linear fit can express them. The
    variance-stabilising motive is sound; the design as built hands a linear
    model a hyperbola. It costs +6.24 min of MAE (p < 1e-15). Tree ensembles
    may recover part of this by splitting on distance — a linear family cannot,
    and this file's number should not be read as a verdict on `perkm` in
    general.

3.  Robustness earns more than any feature choice here. Plain OLS on the same
    hinge design scores 6.5471; switching to Huber buys 0.16 min — three times
    the entire raw-to-hinge feature gain. The incident tail, not the feature
    set, is what a linear model has to be defended against.

`epsilon` is the only hyperparameter that moves anything; `alpha` is inert
across six orders of magnitude (6.3852 to 6.3858 at eps=1.1), which is what one
expects with 9 well-conditioned columns and 640 rows per fold. The candidates
below therefore sweep `epsilon` only, and are kept as a shortlist rather than a
grid.
"""

from sklearn.linear_model import HuberRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Winner of the ablation above. Its margin over `pruned` is not significant;
# it is chosen because it is at least as good on every CV seed and costs
# nothing to build.
DESIGN = "hinge"


def _huber(epsilon, alpha=1e-4):
    """Scaled Huber. StandardScaler is for conditioning only — it does not
    change the fit, but without it IRLS needs far more iterations to converge
    on the one-hot columns."""
    return make_pipeline(
        StandardScaler(),
        HuberRegressor(epsilon=epsilon, alpha=alpha, max_iter=2000),
    )


CANDIDATES = {
    # Best measured: 6.3852 at CV seed 11, 6.3415 averaged over 8 seeds.
    # eps=1.1 is close to the L1 limit, i.e. maximal downweighting of the
    # incident rows, which is the correct instinct given the detached tail (EDA §7).
    "huber_hinge_eps1.1": _huber(1.1),

    # Same, with alpha turned up six orders of magnitude, as evidence that the
    # regularisation path is flat: 6.3858 / 6.3444. Cheap insurance if a
    # refit on different data turns out less well-conditioned.
    "huber_hinge_eps1.1_alpha1": _huber(1.1, alpha=1.0),

    # sklearn's default epsilon; the reference point every number in the
    # docstring's ablation table was measured at. 6.3911 / 6.3534.
    "huber_hinge_eps1.35": _huber(1.35),

    # Nearly Gaussian — the far end of the robustness knob, included to show
    # how little epsilon matters once past ~1.1. 6.3893 / 6.3655.
    "huber_hinge_eps2.0": _huber(2.0),
}
