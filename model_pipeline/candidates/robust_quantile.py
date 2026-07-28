"""Robust and quantile linear regressors — the family built to ignore the tail.

Why this family is a serious contender here, not a fallback: on the `hinge`
design the mean function is *exactly* linear (distance, prep, capped
experience, weather, traffic all enter additively), so nothing is left for a
flexible learner to discover. What is left is an estimation problem, and two
properties of this data decide it:

  1. 3% of rows carry an independent +30..60 min shock. It is unpredictable in
     principle, so the only correct response is to refuse to chase it. Squared
     loss cannot refuse — those rows drag every coefficient up. Pinball loss at
     the median and Huber's linear arm both cap their influence, which is worth
     ~0.15 min of CV MAE over plain OLS (6.55 -> 6.39) for free.

  2. The noise is a random *pace* in min/km, so its scale grows with distance.
     Unweighted fitting therefore lets a handful of long trips dominate, purely
     because their residuals are mechanically bigger. Weighting each row by
     `distance ** -power` is the quantile-regression analogue of GLS: it
     restores efficiency without changing what is being estimated (the
     conditional median is the conditional median at any weighting). Measured,
     this is the single largest win available inside the family — another
     ~0.10 min, and it also *shrinks* the seed-to-seed spread of the CV score.

Rejected after measurement, so nobody has to re-run them:
  TheilSenRegressor  CV MAE 6.59 — its breakdown point is spent on a
                     contamination pattern this data does not have.
  RANSACRegressor    CV MAE 6.37 at best (residual_threshold=8), and only there;
                     it is unstable in the threshold and never beats Huber.
  DESIGN="perkm"     catastrophic for linear models: CV MAE 11.5-15. Dividing
                     the target by distance makes the intercept, prep and
                     experience terms all scale like 1/distance, which no
                     linear model in these columns can express. The design fixes
                     heteroscedasticity by breaking the functional form; the
                     sample weights above fix it without that cost.
"""

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.linear_model import HuberRegressor, QuantileRegressor

DESIGN = "hinge"


class PaceWeighted(BaseEstimator, RegressorMixin):
    """Fit a robust linear model with rows weighted by `Distance_km ** -power`.

    The noise on a delivery is `(pace - 3) * distance`, so a row's residual
    scale is proportional to its distance. Down-weighting by the scale is the
    textbook efficient choice for heteroscedastic M- and quantile-estimation
    (power=1 is the asymptotically efficient weight); the extra power the CV
    prefers reflects that the metric is unweighted MAE, where getting the many
    short trips exactly right pays more than tracking the few long ones.

    Deliberately a thin wrapper rather than a Pipeline: it needs the *unscaled*
    Distance_km column at fit time, which a transformer would have consumed.
    """

    def __init__(self, base=None, power=1.0):
        self.base = base
        self.power = power

    def fit(self, X, y):
        d = np.asarray(X["Distance_km"], dtype=float)
        w = np.clip(d, 0.5, None) ** (-float(self.power))
        w = w / w.mean()
        self.model_ = clone(self.base)
        self.model_.fit(X, np.asarray(y, dtype=float), sample_weight=w)
        return self

    def predict(self, X):
        return self.model_.predict(X)


def _median(alpha=1e-3):
    return QuantileRegressor(quantile=0.5, alpha=alpha, solver="highs")


def _huber(epsilon=1.08, alpha=1e-4):
    return HuberRegressor(epsilon=epsilon, alpha=alpha, max_iter=5000)


CANDIDATES = {
    # Reference points: the family's two workhorses, unweighted.
    "quantile_median_l1_1e-3": _median(alpha=1e-3),
    "huber_eps1.08": _huber(epsilon=1.08, alpha=1e-4),

    # Inverse-distance weighting. power=1 is the principled choice; power=2 is
    # what CV actually prefers, and the two are kept side by side so the
    # bake-off can see whether the extra weighting survives the test split.
    "wquantile_median_invd": PaceWeighted(_median(alpha=1e-3), power=1.0),
    "wquantile_median_invd15": PaceWeighted(_median(alpha=1e-3), power=1.5),
    "whuber_eps1.08_invd2": PaceWeighted(_huber(epsilon=1.08), power=2.0),
}
