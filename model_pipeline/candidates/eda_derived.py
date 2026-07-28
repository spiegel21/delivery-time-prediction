"""The model the EDA actually implies.

Every other candidate file picks an algorithm and tunes it. This one starts
from what the EDA found about the process and writes down the estimator that
follows, which is a different exercise.

Three findings, three consequences:

1. **The noise is a random pace**, so residual variance grows as distance².
   Ordinary least squares assumes constant variance and is therefore
   inefficient here: it lets a single 20 km delivery, whose noise is 10× that
   of a 2 km one, dominate the fit. The efficient (Gauss–Markov) estimator
   weights each row by the inverse of its variance. EDA §4 derives
   `Var(ε|d) = 1/12 + d²/3` — the `d²/3` from the pace band, the `1/12` from
   integer rounding — so the weight is `w ∝ 1/(d² + 1/4)`: a *softened* d²
   law, where the constant 1/4 is the ratio of the two variance terms, an
   identity of the law rather than a tunable knob. Equivalently, it fits the
   *pace* rather than the *time*, which is the quantity that is actually
   identically distributed across rows.

2. **Conditions enter as flat minute penalties**, not as slowdowns proportional
   to distance, so main-effect dummies are right and distance×condition
   interactions are not.

3. **3% of rows carry an unpredictable delay.** Weighting alone does not
   protect against those, so the robust variant applies the same weights under
   a Huber loss.

`weight_power` and `var_floor` are left as parameters rather than fixed so the
bake-off can check the exponent *and* the additive constant instead of taking
the derivation on faith. If the EDA reading is right, power 2 with the 1/4
floor should win — though the floor bends the weight so little (20% at 1 km,
0.06% at 20 km) that its margin over pure `1/d²` should be near zero.
"""

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import HuberRegressor, LinearRegression

DESIGN = "hinge"

DISTANCE_COL = "Distance_km"
VAR_FLOOR = 0.25     # the law's own softening constant: Var(ε|d) = 1/12 + d²/3
                     # gives w ∝ 1/(d² + 1/4), and 1/4 = (1/12)/(1/3) is the
                     # only part of the two variance terms that survives weight
                     # normalisation. It sets a soft distance floor at
                     # √(1/4) = 0.5 km, just below the shortest trip in the
                     # file (0.59 km).
FLOOR = 0.5          # degenerate-input guard for the UNsoftened variants only
                     # (var_floor=0): clips the DISTANCE so a d→0 row cannot
                     # produce an infinite weight. Never binds on real data.


class PaceWeighted(BaseEstimator, RegressorMixin):
    """Linear model weighted by inverse noise variance, `w ∝ 1/(d^p + c)`.

    `var_floor` is the additive constant `c` in the variance law; the derived
    value is 1/4 (with p=2), and 0 recovers the pure-power weight. Reads
    distance out of the design matrix rather than taking it as a separate
    argument, so it satisfies the plain `.fit(X, y)` contract the bake-off
    harness uses on every candidate.
    """

    def __init__(self, weight_power=2.0, var_floor=0.0, robust=False,
                 epsilon=1.35, alpha=1e-4):
        self.weight_power = weight_power
        self.var_floor = var_floor
        self.robust = robust
        self.epsilon = epsilon
        self.alpha = alpha

    def _weights(self, X):
        d = np.asarray(X[DISTANCE_COL], dtype=float)
        if self.var_floor > 0:
            return 1.0 / (d ** self.weight_power + self.var_floor)
        return 1.0 / np.maximum(d, FLOOR) ** self.weight_power

    def fit(self, X, y):
        w = self._weights(X)
        w = w / w.mean()                      # scale-free, for stable alpha
        if self.robust:
            self.model_ = HuberRegressor(epsilon=self.epsilon, alpha=self.alpha,
                                         max_iter=2000)
        else:
            self.model_ = LinearRegression()
        self.model_.fit(np.asarray(X, float), np.asarray(y, float),
                        sample_weight=w)
        return self

    def predict(self, X):
        return self.model_.predict(np.asarray(X, float))


# Names say which loss is actually being minimised. Only the `robust=False`
# entry is least squares; the rest fit a Huber loss under the same weights, and
# calling those "WLS" (as an earlier version did) was simply wrong.
CANDIDATES = {
    # The derivation's own prediction: Var(ε|d) = 1/12 + d²/3, so the weight
    # is the softened law 1/(d² + 1/4).
    "paceweighted_ols_w1/(d2+1/4)": PaceWeighted(weight_power=2.0,
                                                 var_floor=VAR_FLOOR),
    # The unsoftened weight, kept as a control on the additive constant: the
    # law says the two should be near-indistinguishable, and the bake-off
    # checks that instead of assuming it.
    "paceweighted_ols_w1/d2": PaceWeighted(weight_power=2.0),
    "paceweighted_huber_w1/(d2+1/4)": PaceWeighted(weight_power=2.0,
                                                   var_floor=VAR_FLOOR,
                                                   robust=True),
    # Exponent sweep, so the bake-off tests the reading rather than assuming it.
    "paceweighted_huber_w1/d": PaceWeighted(weight_power=1.0, robust=True),
    "paceweighted_huber_w1/d3": PaceWeighted(weight_power=3.0, robust=True),
    # weight_power = 0 is plain unweighted Huber — the control that isolates
    # what the weighting buys. It is deliberately identical to
    # `huber_hinge_eps1.35` in design_sweep.py: two files reaching the same
    # number through different code is a free check that the harness is not
    # doing something surprising.
    "paceweighted_control_unweighted": PaceWeighted(weight_power=0.0, robust=True),
}
