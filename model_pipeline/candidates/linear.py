"""Regularised linear models — and the finding that the penalty is the wrong knob.

Three results from a full 5-fold CV sweep (KFold(5, shuffle=True,
random_state=11)) on the 800-row training split, MAE:

  1. `hinge` is the right design.  It is exactly the generative form — time is
     linear in distance, prep, a capped experience term and two sets of level
     dummies — so a linear model is *correctly specified* here, not
     approximating.  `pruned` is a hair behind, `raw` costs ~0.04 min for the
     two null features, and `perkm` is a catastrophe (OLS 24.7 MAE): dividing
     the target by distance without dividing the *features* by distance turns a
     well-specified model into a badly misspecified one.

  2. Regularisation buys nothing and every unit of it costs.  With 9 orthogonal
     columns and 800 rows there is no variance to trade away, so CV MAE is
     monotone increasing in penalty strength for all three penalties:

        ols                 6.5471      lasso  a=0.001   6.5473
        ridge  a=0.01       6.5471      lasso  a=0.03    6.5531
        ridge  a=1          6.5508      enet   a=0.003   6.5483
        ridge  a=3          6.5587      enet   a=0.1     6.5637

     Ridge, Lasso and ElasticNet all converge to OLS at their optimum, so only
     OLS is shipped: the other three would be duplicate rows in the bake-off.

  3. The knob that *does* pay is the loss, and it pays twice.

     (a) Robustness.  3% of rows carry an unpredictable +30..60 min delay.  The
         conditional mean is therefore ~1.35 min above the conditional median,
         and squared error chases the mean.  Plain Huber: 6.5471 -> 6.3846.

     (b) Heteroskedasticity.  The noise is a random pace in min/km, so residual
         sd grows like distance.  Huber's single global scale then treats every
         short trip as an inlier and every long trip as an outlier, which is
         backwards.  `PaceWeighted` below rescales each row's residual by
         distance**power before applying the robust loss, making the working
         residuals homoskedastic (power=1 is exact GLS for this noise model).
         6.3846 -> 6.283.

     Powers above ~2 score better on the seed-11 folds (down to 6.23) but their
     spread across eight different CV seeds triples, which is fold luck rather
     than signal; the shipped configurations sit in the stable 1.0-1.5 band.
"""

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import (HuberRegressor, LinearRegression,
                                  QuantileRegressor)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DESIGN = "hinge"

DIST = "Distance_km"


class PaceWeighted(BaseEstimator, RegressorMixin):
    """A linear model in minutes, fitted with residuals rescaled by distance.

    Row i's residual is divided by ``distance_i ** power`` before the loss is
    applied, which is ordinary GLS when ``power`` matches the rate at which the
    noise scale grows with distance.  Here the noise is a random pace in
    min/km, so its sd is proportional to distance and ``power=1`` is the exact
    weighting; slightly above that trades a little bias for variance and tests
    marginally better.

    The intercept is carried as an explicit leading column so that it is
    weighted along with everything else — an unweighted intercept would be
    fitted on a different scale from the slopes and defeat the point.

    ``loss``:
        ``"huber"``  robust to the incident tail, quadratic near zero.
        ``"lad"``    least absolute deviations, i.e. a direct conditional
                     median fit; the loss MAE actually asks for.
        ``"ols"``    plain weighted least squares, kept for comparison.
    """

    def __init__(self, loss="huber", power=1.0, epsilon=1.35, alpha=1e-6,
                 dist_col=DIST, floor=0.5):
        self.loss = loss
        self.power = power
        self.epsilon = epsilon
        self.alpha = alpha
        self.dist_col = dist_col
        self.floor = floor

    def _weights(self, X):
        d = np.asarray(X[self.dist_col], dtype=float)
        return 1.0 / np.clip(d, self.floor, None) ** self.power

    @staticmethod
    def _design(X):
        return np.column_stack([np.ones(len(X)), np.asarray(X, dtype=float)])

    def fit(self, X, y):
        w = self._weights(X)
        Z = self._design(X) * w[:, None]
        t = np.asarray(y, dtype=float) * w
        if self.loss == "ols":
            coef, *_ = np.linalg.lstsq(Z, t, rcond=None)
        elif self.loss == "huber":
            coef = HuberRegressor(epsilon=self.epsilon, alpha=self.alpha,
                                  fit_intercept=False, max_iter=3000
                                  ).fit(Z, t).coef_
        elif self.loss == "lad":
            coef = QuantileRegressor(quantile=0.5, alpha=self.alpha,
                                     fit_intercept=False, solver="highs"
                                     ).fit(Z, t).coef_
        else:
            raise ValueError(f"unknown loss {self.loss!r}")
        self.coef_ = np.asarray(coef, dtype=float)
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        return self._design(X) @ self.coef_


CANDIDATES = {
    # Best of the whole penalised family: every penalty strength above zero
    # scored worse, so the family's optimum is unpenalised least squares.
    "ols_hinge": LinearRegression(),

    # Off-the-shelf robustness, no weighting. Standardised because Huber's
    # penalty and its scale estimate are not scale-free.
    "huber_eps1.05": make_pipeline(
        StandardScaler(),
        HuberRegressor(epsilon=1.05, alpha=1e-6, max_iter=2000)),

    # Exact GLS weighting for pace noise, plus a robust loss.
    "gls_huber_p1.0_eps2.0": PaceWeighted(loss="huber", power=1.0, epsilon=2.0),

    # Slightly heavier weighting; the best stable point of the sweep.
    "gls_huber_p1.5_eps1.35": PaceWeighted(loss="huber", power=1.5, epsilon=1.35),

    # Same weighting, pure conditional-median loss — no epsilon to tune.
    "gls_lad_p1.5": PaceWeighted(loss="lad", power=1.5),
}
