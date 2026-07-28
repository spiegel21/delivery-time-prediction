"""Neural and kernel methods — margin-based losses beat squared loss here.

Every estimator standardises its inputs first (mandatory for SVR/KernelRidge/
MLP/KNN, whose distance and weight-decay geometry is scale-dependent), and the
squared-loss learners additionally standardise the target: KernelRidge has no
intercept term and MLP's optimiser is badly conditioned on a target with mean
~57, so without it both underfit by whole minutes.

What the sweep found, tuning MAE with 5-fold KFold(shuffle, random_state=11)
on the 800-row training split, featurizer refit inside every fold:

  * The conditional median of this target is *linear* in the `hinge` design, so
    nothing is gained by curvature. The winning kernel models are the ones that
    are barely nonlinear — RBF at gamma 0.002 is a linear model wearing a
    kernel — and pushing gamma up costs MAE monotonically.
  * What separates the family is the *loss*, not the capacity. SVR's
    epsilon-insensitive (L1-like) loss ignores the 3% incident tail and lands
    at ~6.36 CV MAE; the squared-loss members of the same family (KernelRidge,
    MLP) plateau at 6.56-6.60 no matter how they are tuned, because the tail
    drags their fits. That 0.2 min gap is the whole story of this file.
  * KNeighborsRegressor is hopeless (best 9.51 at k=25, distance-weighted) and
    is deliberately excluded: with distance-proportional noise, neighbours in
    feature space are not neighbours in target space, and averaging them
    smooths away the linear distance term the target is mostly made of.

DESIGN = "hinge": best for every SVR-linear configuration and for both
squared-loss members. `raw` edged out `hinge` by ~0.02 for the near-linear RBF,
inside the 0.03 seed-to-seed sd, and only by giving the model two features EDA
proved are noise — not a real win.
"""

from sklearn.compose import TransformedTargetRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

DESIGN = "hinge"


def _scaled(estimator):
    """Standardise X only — enough for the epsilon-insensitive learners."""
    return make_pipeline(StandardScaler(), estimator)


def _scaled_xy(estimator):
    """Standardise X and y — required by the squared-loss learners."""
    return TransformedTargetRegressor(
        regressor=make_pipeline(StandardScaler(), estimator),
        transformer=StandardScaler(),
    )


CANDIDATES = {
    # Near-linear RBF: gamma this small makes the kernel effectively linear,
    # with just enough slack to bend. Best of the family.
    "svr_rbf_C300_g0.002_eps1": _scaled(
        SVR(kernel="rbf", C=300, gamma=0.002, epsilon=1.0)),

    # The same idea one notch less flat — kept because it is the cheapest
    # honest test of whether any curvature at all is real.
    "svr_rbf_C30_g0.01_eps1": _scaled(
        SVR(kernel="rbf", C=30, gamma=0.01, epsilon=1.0)),

    # Explicitly linear SVR: statistically indistinguishable from the flat RBF
    # and far more interpretable, which is what makes it the one to prefer.
    "svr_linear_C1_eps1.0": _scaled(
        SVR(kernel="linear", C=1.0, epsilon=1.0)),
    "svr_linear_C3_eps0.7": _scaled(
        SVR(kernel="linear", C=3.0, epsilon=0.7)),

    # Squared-loss control #1: same RBF geometry, L2 loss. The gap to the SVRs
    # above is the cost of not being robust to the incident tail.
    "kernelridge_rbf_a0.01_g0.002": _scaled_xy(
        KernelRidge(kernel="rbf", alpha=0.01, gamma=0.002)),

    # Squared-loss control #2: the smallest net that trains stably here. Larger
    # or less-regularised nets were uniformly worse; alpha=10 with 16 hidden
    # units is where the sweep stopped improving.
    "mlp_16_alpha10_lbfgs": _scaled_xy(
        MLPRegressor(hidden_layer_sizes=(16,), alpha=10.0, solver="lbfgs",
                     max_iter=4000, random_state=0)),
}
