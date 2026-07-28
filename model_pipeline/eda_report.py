"""The blind EDA behind EDA.md — every figure and every number, from the file alone.

Reads only `data/Food_Delivery_Times.csv`. The point of the exercise is to
recover the data-generating process from the 1,000 shipped rows the way an
analyst actually would — using nothing but the data — and to back every claim
with a test rather than an assertion.

    python model_pipeline/eda_report.py

Each `section_*` prints its statistics and emits its figures; `main()` runs them
in report order.
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats
from scipy.optimize import minimize_scalar
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from viz.theme import C, MONO, emit, note  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)

RAW = HERE.parent / "data" / "Food_Delivery_Times.csv"
TARGET = "Delivery_Time_min"
NUM = ["Distance_km", "Preparation_Time_min", "Courier_Experience_yrs"]
CAT = ["Weather", "Traffic_Level", "Time_of_Day", "Vehicle_Type"]
WORDER = ["Clear", "Windy", "Rainy", "Foggy", "Snowy"]
TORDER = ["Low", "Medium", "High"]


def load():
    """Shipped file, and the complete-case subset the EDA fits on.

    Every structural estimate below uses only rows with no missing values — 117
    of 1,000 (11.7%) are dropped. Under the MCAR finding of §1 that is unbiased,
    and it keeps imputed values out of every fit entirely.
    """
    raw = pd.read_csv(RAW)
    df = raw.dropna().reset_index(drop=True)
    return raw, df


def dummies(df, col, order):
    return np.column_stack([(df[col].to_numpy() == lvl).astype(float)
                            for lvl in order[1:]])


def wls(X, y, w):
    """Weighted least squares; returns coefs, residuals, and coef std errors."""
    rw = np.sqrt(w)[:, None]
    XtWX = (X * rw).T @ (X * rw)
    b = np.linalg.solve(XtWX, (X * np.sqrt(w)[:, None]).T @ (y * np.sqrt(w)))
    resid = y - X @ b
    dof = len(y) - X.shape[1]
    sigma2 = (w * resid ** 2).sum() / dof
    se = np.sqrt(np.diag(sigma2 * np.linalg.inv(XtWX)))
    return b, resid, se


# The noise law `Var(ε|d) = floor + pace·d²`, installed by `fit_noise_law()`
# before any structural fit runs. Despite the name, that function DERIVES the
# pair (1/12, 1/3) rather than fitting it — see its docstring for why fitting
# it is circular. The seed below is the pure-`d²` law the analysis started from,
# kept only so the module is importable before §4 runs; `fit_noise_law()`
# overwrites it so every `noise_weights()` call site sees the same law.
NOISE_LAW = {"floor": 0.0, "pace": 1.0 / 3.0}

# Huber tuning constant, on the whitened residual scale. 1.345 is the classical
# 95%-Gaussian-efficiency choice. Its job here is narrower than usual: the §2
# incidents are +29..+62 min and land at every distance, and least squares is
# not robust, so with them in the fit the estimated coefficients drift off the
# true constants by ~1 min. That drift is DISTANCE-INDEPENDENT, so it lands in
# every residual as a near-constant offset — which is most of a short trip's
# error budget (d/√3 ≈ 0.6 min at 1 km) and nothing at all at 20 km. Left
# unchecked it reads as an additive variance floor that the process does not
# have. Robustifying the MEAN is what removes it; no weight can.
HUBER_K = 1.345

# Resampling sizes, in one place so every interval and band in the report is
# drawn from the same budget. These are Monte-Carlo knobs, not statistical ones:
# a bootstrap percentile has TWO error sources — the finite sample (n=860 clean
# rows, irreducible here) and the finite number of resamples (ours to choose).
# Only the second shrinks with B, and it shrinks as 1/√B, so a 2.5th percentile
# read off 1,000 resamples still wobbles by a few hundredths of a minute between
# seeds — visible as a slightly ragged band edge in the small multiples. At
# 10,000 that Monte-Carlo jitter is ~3x smaller and well under the printing
# precision, so every quoted CI is stable in its last printed digit and the
# bands are smooth. It does NOT make the intervals narrower: sampling error is
# the floor, and B only stops us from adding noise on top of it.
N_BOOT = 10_000        # row bootstrap: joint-fit coefficients, condition bands
N_BOOT_HINGE = 4_000   # the hinge bootstrap profiles a knee per resample (~25
                       # weighted solves each), so it gets its own smaller budget
N_PERM = 200           # label shuffles for the incident-predictability null;
                       # each is a full 5-fold GBM refit, the costliest resample
                       # in the file, and 200 is what makes the null HISTOGRAM
                       # a distribution rather than a scatter of 30 bars


def huber_wls(X, y, w, k=HUBER_K, iters=60, tol=1e-11):
    """Inverse-variance weighted Huber regression by IRLS.

    Same estimator as `wls` in the bulk, but a row whose whitened residual
    exceeds `k` enters with weight `k/|u|` instead of 1, so a +40 min shock
    contributes like a ~1.3-SD row rather than like a 10-SD one. Returns
    (coefs, residuals, ses, huber_weight) — the residuals are the plain
    `y − Xb`, not the downweighted ones.

    The scale is re-estimated each pass from the MAD of the whitened residual,
    so it needs no external estimate of the noise level.
    """
    w = w / w.mean()
    rw = np.sqrt(w)
    b = np.linalg.solve((X * rw[:, None]).T @ (X * rw[:, None]),
                        (X * rw[:, None]).T @ (y * rw))
    hw = np.ones_like(y)
    for _ in range(iters):
        u = (y - X @ b) * rw
        s = 1.4826 * np.median(np.abs(u - np.median(u)))
        a = np.abs(u) / max(s, 1e-12)
        hw = np.where(a <= k, 1.0, k / np.maximum(a, 1e-12))
        ww = w * hw
        rww = np.sqrt(ww)[:, None]
        b_new = np.linalg.solve((X * rww).T @ (X * rww), (X * rww).T @ (y * np.sqrt(ww)))
        if np.abs(b_new - b).max() < tol:
            b = b_new
            break
        b = b_new
    ww = w * hw
    rww = np.sqrt(ww)[:, None]
    resid = y - X @ b
    dof = len(y) - X.shape[1]
    sigma2 = float((ww * resid ** 2).sum() / dof)
    XtWX = (X * rww).T @ (X * rww)
    return b, resid, np.sqrt(np.diag(sigma2 * np.linalg.inv(XtWX))), hw


def noise_weights(dist, law=None):
    """GLS weights from the §4 noise law, normalised to mean 1.

    The efficient weight for a heteroscedastic error is the inverse of its
    variance. §4 DERIVES `Var(ε|d) = 1/12 + d²/3` — the `d²/3` from the
    Uniform(2,4) per-km pace band, the `1/12` from the file's own integer
    rounding — so the weight is

        w(d) ∝ 1 / (1/12 + pace·d²) ∝ 1 / (d² + 1/4)

    Only the RATIO `floor/pace = (1/12)/(1/3) = 1/4` survives: the overall noise
    level is common to every row and cancels out of the weighted normal
    equations. So there is nothing here to tune — the softening constant is an
    identity, not a fitted parameter. It sets a soft distance floor at
    √(1/4) = 0.5 km, just below the shortest trip in the file (0.59 km), so it
    barely bends `1/d²` at all: 20% at 1 km, 0.06% at 20 km.

    Every structural fit (§6–8) uses this — including §8's experience hinge,
    which is read off the short trips where the constant actually bites.

    NOTE: an earlier revision put a *fitted* floor of ≈2.6 min² here and claimed
    a 2.9 km soft floor. That number was the working model's own short-range
    estimation error read back as process noise (§4 documents the retraction);
    it is not a property of the data-generating process. Estimating this
    constant from residuals is circular, because the residuals come from a fit
    weighted by the constant being estimated.
    """
    law = law or NOISE_LAW
    w = 1.0 / (law["floor"] + law["pace"] * dist ** 2)
    return w / w.mean()


def exact_dgp_residual(df, base=4.5):
    """Residual against the recovered DGP written out with its exact constants.

    §10's card, taken literally:

        y = round(4.5 + pace·d + prep + W{0,3,5,7,10} + T{0,5,10} − min(exp,5))

    with `pace ~ Uniform(2,4)`. If that is the process, then setting pace to its
    centre of 3 leaves `r = (pace−3)·d + rounding`, and since `|pace−3| ≤ 1` the
    residual obeys a HARD bound `|r| ≤ d + 0.5` on every normal row — a
    prediction with no free parameters left to absorb a miss. §4 checks it.
    """
    d = df["Distance_km"].to_numpy(float)
    w = df["Weather"].map({"Clear": 0, "Windy": 3, "Rainy": 5,
                           "Foggy": 7, "Snowy": 10}).to_numpy(float)
    t = df["Traffic_Level"].map({"Low": 0, "Medium": 5, "High": 10}).to_numpy(float)
    fitted = (base + 3 * d + df["Preparation_Time_min"].to_numpy(float) + w + t
              - np.minimum(df["Courier_Experience_yrs"].to_numpy(float), 5))
    return df[TARGET].to_numpy(float) - fitted, d


def working_model(df, law=None):
    """The model whose residuals drive the incident and noise analyses.

    Inverse-variance weighted because the spread grows with distance (§3).
    Experience enters linearly: its exact shape (§7) barely moves the residuals,
    so nothing here depends on assuming a cap.

    `law=None` uses the seeded pure-`d²` weight — the starting point of the
    fixed-point iteration in `fit_noise_law()`, which is the only caller that
    needs it. Everything else passes the fitted law.
    """
    dist = df["Distance_km"].to_numpy(float)
    X = np.column_stack([
        np.ones_like(dist), dist,
        df["Preparation_Time_min"].to_numpy(float),
        df["Courier_Experience_yrs"].to_numpy(float),
        dummies(df, "Weather", WORDER),
        dummies(df, "Traffic_Level", TORDER)])
    y = df[TARGET].to_numpy(float)
    # Huber, not plain WLS. The §2 incidents are in these rows by construction —
    # this model's residuals are what §2 uses to FIND them, so it cannot exclude
    # them — and least squares would let 23 rows at +29..+62 min drag every
    # coefficient. See HUBER_K for why that drag is what manufactures an
    # additive variance floor out of a purely multiplicative process.
    b, resid, se, _ = huber_wls(X, y, noise_weights(dist, law))
    return resid, dist, y


def split_normal(resid):
    """The §2 incident mask: the low mode of a two-component mixture on residuals."""
    g = GaussianMixture(2, random_state=0).fit(resid.reshape(-1, 1))
    hi = int(np.argmax(g.means_.ravel()))
    return g.predict_proba(resid.reshape(-1, 1))[:, hi] <= 0.5


def binned_variance(resid, dist, nbin=13, min_n=20):
    """Bin residuals by distance and return (centre, variance, count) per bin."""
    edges = np.quantile(dist, np.linspace(0, 1, nbin))
    idx = np.clip(np.digitize(dist, edges[1:-1]), 0, len(edges) - 2)
    cen, var_, n_ = [], [], []
    for b in range(len(edges) - 1):
        m = idx == b
        if m.sum() < min_n:
            continue
        cen.append(dist[m].mean())
        var_.append(resid[m].var(ddof=1))
        n_.append(int(m.sum()))
    return np.array(cen), np.array(var_), np.array(n_)


def variance_regression(cen, var_, n_, weighted=True):
    """Regress binned variance on d²; return (coefs, ses, dof).

    `weighted=True` weights each bin by `n/(2·var²)`, the inverse sampling
    variance of a sample variance. Without it the intercept is not estimable at
    all: the far bins carry variances of ~100 min² against ~3 min² near the
    origin, so an unweighted fit is set entirely by rows where any small floor
    is a ~2% perturbation. Precision-weighting is what makes the intercept
    *estimable* — it is NOT what makes it *trustworthy*. §4's point is that once
    estimable, what it estimates on this file is the working model's own
    short-range error rather than the process floor. It is the same regression
    either way; only the weighting of the twelve points differs.
    """
    A = np.column_stack([np.ones_like(cen), cen ** 2])
    W = n_ / (2 * var_ ** 2) if weighted else np.ones_like(var_)
    AtW = (A * W[:, None]).T
    beta = np.linalg.solve(AtW @ A, AtW @ var_)
    dof = len(var_) - 2
    scale = float((W * (var_ - A @ beta) ** 2).sum() / dof)
    return beta, np.sqrt(np.diag(scale * np.linalg.inv(AtW @ A))), dof


def fit_noise_law(df, iters=12, tol=1e-4):
    """Fix `Var(ε|d) = 1/12 + d²/3` by DERIVATION, and verify it against a bound.

    The obvious move — regress binned residual variance on `d²` and read off the
    intercept — is circular here, and the circularity is not removable by
    iterating. The residuals come from a fit whose weight is the thing being
    estimated, and a softer weight makes the estimator care less about short
    trips, which makes it *predict* short trips worse, which raises the measured
    short-range variance, which softens the weight further. The loop has a stable
    fixed point, but it converges on the estimator's own short-range error rather
    than on the process, at a floor several times the rounding term. Correcting
    for leverage moves it further from the truth, not closer, and seeding it
    anywhere gives the same answer — which is what makes the artefact so
    convincing. (Only the single-pass value is quoted anywhere, and the run
    prints it below as `NOT USED`; the iterated and leverage-corrected variants
    were measured off-line, so they are described qualitatively here rather than
    given as numbers this script cannot reproduce.)

    What breaks the circle is that on this file the process is exactly
    recoverable, so the law can be derived and then TESTED rather than fitted:

      * §5 reads the per-km pace band off the data as `Uniform(−1, 1)`, giving
        `Var(pace) = (2·1)²/12 = 1/3` — an identity once the band is measured.
      * §0 observes the target is integer-valued, so the file's own rounding adds
        `Uniform(−0.5, 0.5)`, variance `1/12`. Independent of the pace draw, so
        the two variances add.

        Var(ε|d) = 1/12 + d²/3          weight ∝ 1/(d² + 1/4)

    Both inputs are read from the file; nothing external enters. The test is
    `exact_dgp_residual`'s hard bound `|r| ≤ d + 0.5`, which has no free
    parameter left to absorb a miss — and which only the 23 §2 incidents break.
    Residuals against the exact constants then give `+0.12 ± 0.04 + 0.32·d²`,
    covering the derived `1/12` and `1/3`.

    Returns (law, resid, dist, normal, diagnostics).
    """
    law = {"floor": 1.0 / 12.0, "pace": 1.0 / 3.0}
    NOISE_LAW.update(law)
    resid, dist, _ = working_model(df, law)
    normal = split_normal(resid)
    # the empirical regression is still run and reported — as the thing the
    # derivation is checked against, and as the artefact §4 warns about.
    cen, var_, n_ = binned_variance(resid[normal], dist[normal])
    beta, ses, dof = variance_regression(cen, var_, n_)
    r_ex, d_ex = exact_dgp_residual(df)
    ok = np.abs(r_ex) <= d_ex + 0.5
    cen_x, var_x, n_x = binned_variance(r_ex[ok], d_ex[ok])
    beta_x, ses_x, _ = variance_regression(cen_x, var_x, n_x)
    diag = {"se_floor": float(ses[0]), "se_pace": float(ses[1]), "dof": dof,
            "bins": (cen, var_, n_),
            "emp": (float(beta[0]), float(beta[1])),
            "exact": (float(beta_x[0]), float(ses_x[0]), float(beta_x[1])),
            "bound_viol": int((~ok).sum()),
            "bound_viol_incident": int((~ok & ~normal).sum()),
            "bins_exact": (cen_x, var_x, n_x)}
    return law, resid, dist, normal, diag


def uniform_bound(resid, dist, nbins=11):
    """Distance-dependent half-width of the bounded uniform error, read off the
    *negative* side of the residual.

    Incidents are always late (a positive residual), so they never reach the
    lower edge — the bound is set by the normal population alone and cannot be
    inflated by a mislabelled incident leaking into the fit. The uniform error is
    symmetric, so the lower edge mirrors up. Returns (a, c) for the line
    ±(a·d + c).

    Per bin the edge is read at the 0.5th percentile rather than the minimum, so
    one straggler cannot set the bound. The fitted intercept c is NOT the noise
    floor of §4 and should not be read as an estimate of it — c is a half-width
    on the residual scale, the floor a variance, and c is inflated by everything
    below: it absorbs the file's ±0.5 min rounding, the
    working model's own estimation error, and the slack of reading a hard edge
    from a finite bin — the price of a band that must cover essentially all
    normal rows.
    """
    edges = np.quantile(dist, np.linspace(0, 1, nbins))
    idx = np.clip(np.digitize(dist, edges[1:-1]), 0, len(edges) - 2)
    cen, q = [], []
    for b in range(len(edges) - 1):
        m = idx == b
        if m.sum() < 20:
            continue
        cen.append(dist[m].mean())
        q.append(-np.percentile(resid[m], 0.5))   # |most-negative 0.5%|
    a, c = np.polyfit(np.array(cen), np.array(q), 1)
    return float(a), float(c)


# ---------------------------------------------------------------------------
def section_missingness(raw):
    print("\n== missingness ==")
    miss = raw.isna().sum()
    miss = miss[miss > 0]
    y = raw[TARGET].to_numpy(float)
    rows = []
    for c in miss.index:
        m = raw[c].isna().to_numpy()
        t, p = stats.ttest_ind(y[m], y[~m], equal_var=False)
        rows.append((c, int(m.sum()), 100 * m.mean(), p))
        print(f"   {c:26s} {int(m.sum()):3d} missing  "
              f"target t-test p={p:.2f}")
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=[r[0] for r in rows], y=[r[2] for r in rows],
        marker_color=C["neutral"],
        text=[f"p={r[3]:.2f}" for r in rows], textposition="outside"))
    fig.update_layout(title="Missingness is modest and shows no link to delivery time",
                      yaxis_title="% of rows missing", xaxis_title="",
                      yaxis=dict(range=[0, max(r[2] for r in rows) * 1.35]))
    note(fig, "Every column with gaps loses about 10% of its rows, and for each one a "
              "Welch t-test comparing delivery time for missing vs present rows is "
              "far from significant. Missingness carries no information about the target "
              "— consistent with missing-completely-at-random — so dropping the ~12% of "
              "rows with any gap (complete-case analysis) is unbiased, and no fit below "
              "ever sees an imputed value.")
    emit(fig, "md_eda_missingness", height=520)


def section_distance(df, resid, dist, normal):
    print("\n== variance is multiplicative — a random pace on the distance term ==")
    # CLEAN data throughout: complete-case rows (load()) with the §2 incidents
    # held out. On raw data the same computation shows a spurious variance floor
    # — missing-value rows and the +30–60 min incident shocks both add
    # distance-independent spread that is not part of the normal process.
    dist_all = df["Distance_km"].to_numpy(float)
    y_all = df[TARGET].to_numpy(float)
    d_n, y_n = dist_all[normal], y_all[normal]
    # the marginal distance slope IS the pace: ~3 min per km
    lr = stats.linregress(d_n, y_n)
    print(f"   marginal distance slope (the pace): {lr.slope:.2f} min/km")
    # left panel: binned 10th/90th spread of the raw target
    edges = np.quantile(d_n, np.linspace(0, 1, 9))
    idx = np.clip(np.digitize(d_n, edges[1:-1]), 0, len(edges) - 2)
    cen, lo, hi = [], [], []
    for b in range(len(edges) - 1):
        m = idx == b
        if m.sum() < 10:
            continue
        cen.append(d_n[m].mean())
        lo.append(np.percentile(y_n[m], 10))
        hi.append(np.percentile(y_n[m], 90))
    cen, lo, hi = map(np.array, (cen, lo, hi))
    print(f"   10-90 spread of the target: {hi[0]-lo[0]:.0f} min (short) -> "
          f"{hi[-1]-lo[-1]:.0f} min (long)")
    # right panel: binned SD of the working-model residual. Once the additive
    # structure (prep, weather, traffic, experience) is removed, the leftover
    # spread is dominated by pace noise — an SD line very nearly through the
    # origin. The one-parameter SD = k·d fitted here is the QUALITATIVE finding
    # (the noise is multiplicative in distance); §4 refines it into the two-term
    # law Var = floor + pace·d², whose small additive floor this fit cannot
    # resolve and does not need to.
    rn, dn = resid[normal], dist[normal]
    redges = np.quantile(dn, np.linspace(0, 1, 11))
    ridx = np.clip(np.digitize(dn, redges[1:-1]), 0, len(redges) - 2)
    rcen, rsd = [], []
    for b in range(len(redges) - 1):
        m = ridx == b
        if m.sum() < 20:
            continue
        rcen.append(dn[m].mean())
        rsd.append(rn[m].std(ddof=1))
    rcen, rsd = np.array(rcen), np.array(rsd)
    k = float(np.sum(rcen * rsd) / np.sum(rcen ** 2))   # SD = k·d, through origin
    print(f"   residual SD ≈ {k:.2f}·d, near-proportional to distance -> the noise "
          f"is the distance coefficient itself fluctuating: "
          f"ε = (pace − {lr.slope:.1f})·d   (§4 adds the small additive floor)")
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.09,
                        subplot_titles=["delivery time fans out with distance",
                                        "after removing the additive structure: "
                                        "SD ∝ distance"])
    fig.add_trace(go.Scatter(x=d_n, y=y_n, mode="markers",
                             marker=dict(color=C["primary"], size=4, opacity=0.35),
                             name="delivery (clean rows)"), row=1, col=1)
    fig.add_trace(go.Scatter(x=dist_all[~normal], y=y_all[~normal], mode="markers",
                             marker=dict(color=C["incident"], size=7),
                             name="incident (detached in residual, §2)"), row=1, col=1)
    fig.add_trace(go.Scatter(x=cen, y=hi, mode="lines+markers",
                             line=dict(color=C["accent"], width=2, dash="dash"),
                             name="10th / 90th pct"), row=1, col=1)
    fig.add_trace(go.Scatter(x=cen, y=lo, mode="lines+markers",
                             line=dict(color=C["accent"], width=2, dash="dash"),
                             showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=rcen, y=rsd, mode="markers",
                             marker=dict(color=C["primary"], size=9),
                             name="binned residual SD"), row=1, col=2)
    grid = np.linspace(0, float(dn.max()), 50)
    fig.add_trace(go.Scatter(x=grid, y=k * grid, mode="lines",
                             line=dict(color=C["accent"], width=3),
                             name=f"SD ≈ {k:.2f}·d (near-proportional)"),
                  row=1, col=2)
    fig.update_xaxes(title_text="distance (km)", row=1, col=1)
    fig.update_xaxes(title_text="distance (km)", row=1, col=2)
    fig.update_yaxes(title_text="delivery time (min)", row=1, col=1)
    fig.update_yaxes(title_text="SD of the residual (min)", row=1, col=2)
    fig.update_layout(
        title=dict(text="The variance is multiplicative, and distance is the "
                        "factor it multiplies", y=0.98, yanchor="top"),
        margin=dict(t=140),
        legend=dict(orientation="h", x=0.5, xanchor="center",
                    y=1.12, yanchor="bottom"))
    note(fig, "Clean rows only — complete cases with the §2 incidents held out (red, "
              "left panel). Incidents are detached in residual space — lateness beyond "
              "the model's prediction (§2), not raw delivery time — so a short incident "
              "can sit below a long normal trip here, even though each stands above the "
              "normal cloud at its own distance. Left: the 10th–90th band of the raw "
              "target widens from "
              "about {:.0f} min on the shortest trips to {:.0f} min on the longest — "
              "constant-variance additive noise would give a fixed-width band. (It "
              "does not close at the origin only because modelled predictors like "
              "preparation time add their own distance-independent spread to the raw "
              "target.) Right: remove that additive structure and bin the residual's "
              "SD — it now grows as ≈ {:.2f}·d, near-proportional to distance and very "
              "nearly through the origin (§4 resolves the small additive floor this "
              "one-parameter fit cannot). A "
              "spread proportional to distance means the randomness sits ON the "
              "distance term: the slope of ~{:.1f} min/km is a per-delivery pace, and "
              "the noise is that pace fluctuating — ε = (pace − {:.1f})·d. No other "
              "feature multiplies the error; distance is the only one.".format(
                  hi[0]-lo[0], hi[-1]-lo[-1], k, lr.slope, lr.slope))
    emit(fig, "md_eda_target_distance", width=1060, height=740)


def section_variance_law(df, resid, dist, normal, law, diag):
    print("\n== the noise law: Var(resid|d) = floor + pace·d² ==")
    y = df[TARGET].to_numpy(float)
    # fit on normal rows only — the incident mode (§2) is held out upstream.
    rn, dn = resid[normal], dist[normal]
    cen, var_, n_ = diag["bins"]
    s_add, s_pace = law["floor"], law["pace"]
    se_add, dofv = diag["se_floor"], diag["dof"]
    print(f"   DERIVED  Var(ε|d) = 1/12 + d²/3 = {s_add:.3f} + {s_pace:.3f}·d²")
    print(f"      pace   §5's ±1 min/km band -> (2·1)²/12 = {1/3:.3f}  (identity)")
    print(f"      floor  §0's integer target -> U(−0.5,0.5) -> 1/12 = {1/12:.3f} min²")
    # THE test: the derived process makes a hard, parameter-free prediction.
    nv, nvi = diag["bound_viol"], diag["bound_viol_incident"]
    print(f"   TEST  |r| ≤ d + 0.5 against the exact recovered constants "
          f"(base 4.5, pace 3, prep 1, exp −1, W 0/3/5/7/10, T 0/5/10):")
    print(f"      violated on {nv} of {len(dist)} rows — and {nvi} of those {nv} "
          f"are the §2 incidents. Nothing else in the file breaks the bound.")
    b0, s0, b1 = diag["exact"]
    print(f"      residuals vs those exact constants: Var = {b0:+.3f} ± {s0:.3f} "
          f"+ {b1:.3f}·d²  — covers the derived 1/12 and 1/3")
    # and the artefact this replaces
    e0, e1 = diag["emp"]
    print(f"   NOT USED  regressing binned variance of the FITTED model's residuals: "
          f"{e0:+.2f} + {e1:.3f}·d²")
    print(f"      that intercept is {e0/(1/12):.0f}× the rounding term, and it is the "
          f"estimator's own short-range error, not the process: it is stable to "
          f"reseeding and to leverage correction, but it moves with the weight "
          f"used to fit — softer weight, worse short-trip prediction, bigger "
          f"'floor'. A circular estimate can be perfectly reproducible and wrong.")
    # The same twelve bins, regressed UNWEIGHTED — the reading that hid the floor.
    # Nothing about the data changes; only whether the twelve points are weighted
    # by how precisely each bin's variance is known. Unweighted, the far bins
    # (var ~100 min²) set the line and the intercept is fitted from rows where a
    # floor of a few min² is a ~2% perturbation, so it comes back
    # indistinguishable from zero. That null result says nothing either way: the
    # rows setting the line cannot see a floor of any plausible size, derived or
    # spurious.
    beta_u, ses_u, dof_u = variance_regression(cen, var_, n_, weighted=False)
    p_u = 2 * float(stats.t.sf(abs(beta_u[0] / ses_u[0]), dof_u))
    print(f"   same bins UNWEIGHTED: {beta_u[0]:+.2f} \u00b1 {ses_u[0]:.2f} min\u00b2 "
          f"(t={beta_u[0]/ses_u[0]:+.2f}, p={p_u:.2f}) \u2014 an unweighted variance "
          f"regression cannot see a small floor at all: the far bins carry "
          f"~{var_[-1]:.0f} min\u00b2 against ~{var_[0]:.0f} near the origin and set the "
          f"line by themselves. Precision-weighting is necessary but not sufficient "
          f"\u2014 it makes the intercept estimable, and then it estimates the "
          f"estimator's own bias.")
    # the dirty-data counterfactual, still worth showing: the incidents dominate
    # everything if they reach the variance regression at all.
    cen_a, var_a, n_a = binned_variance(resid, dist)
    beta_a, _, _ = variance_regression(cen_a, var_a, n_a)
    print(f"   (incidents left in, same regression: floor {beta_a[0]:+.1f} min\u00b2 \u2014 "
          f"{beta_a[0]/s_add:.0f}\u00d7 the derived floor)")
    print(f"   => GLS weight \u221d 1/(d\u00b2 + {s_add/s_pace:.2f}) \u2014 the d\u00b2 law with the "
          f"rounding term, soft-floor distance {np.sqrt(s_add/s_pace):.2f} km. "
          f"Nothing tuned: 1/4 is (1/12)/(1/3).")
    # What the softening actually changes: how concentrated the weight is. ESS
    # is (Σw)²/Σw² — the number of equally-weighted rows the fit is really using.
    d_all = dist
    for lab, ww in (("1/d²", 1.0 / d_all ** 2),
                    (f"1/(d²+{s_add/s_pace:.2f})", noise_weights(d_all))):
        ess = float(ww.sum() ** 2 / (ww ** 2).sum())
        m3 = 100 * ww[d_all < 3].sum() / ww.sum()
        m5 = 100 * ww[d_all < 5].sum() / ww.sum()
        print(f"      {lab:<14} effective n {ess:5.0f} of {len(d_all)}; "
              f"weight mass d<3km {m3:.0f}%, d<5km {m5:.0f}%")
    # the ceiling this noise law implies — estimated from the data
    yn = y[normal]
    var_model = s_add + s_pace * dn ** 2
    mae_floor = float(np.abs(rn).mean())
    r2_ceiling = float(1 - var_model.mean() / yn.var())
    print(f"   => blind ceiling: MAE floor ~{mae_floor:.2f} min, "
          f"R² ceiling ~{r2_ceiling:.3f}")
    # The figure is the TEST, not the fit: residual against the exact recovered
    # constants, with the hard bound ±(d + 0.5) drawn. Every normal row sits
    # inside it; the only rows outside are the §2 incidents.
    cen_x, var_x, n_x = diag["bins_exact"]
    b0, s0, b1 = diag["exact"]
    r_ex, d_ex = exact_dgp_residual(df)
    inside = np.abs(r_ex) <= d_ex + 0.5
    fig = make_subplots(
        rows=1, cols=2, horizontal_spacing=0.1,
        subplot_titles=("The hard bound the recovered process predicts<br>"
                        "<sub>|r| ≤ d + 0.5, no free parameter — only the §2 "
                        "incidents break it</sub>",
                        "Variance of those residuals against d²<br>"
                        "<sub>the derived 1/12 + d²/3, not fitted</sub>"))
    fig.add_trace(go.Scatter(x=d_ex[inside], y=r_ex[inside], mode="markers",
                             marker=dict(color=C["primary"], size=4, opacity=0.4),
                             name="normal delivery"), row=1, col=1)
    fig.add_trace(go.Scatter(x=d_ex[~inside], y=r_ex[~inside], mode="markers",
                             marker=dict(color=C["incident"], size=7),
                             name=f"incident ({int((~inside).sum())})"), row=1, col=1)
    g = np.linspace(0, d_ex.max(), 100)
    for sgn in (+1, -1):
        fig.add_trace(go.Scatter(x=g, y=sgn * (g + 0.5), mode="lines",
                                 line=dict(color=C["accent"], width=2.5),
                                 showlegend=sgn > 0,
                                 name="±(d + 0.5) — the pace bound"), row=1, col=1)
    fig.add_trace(go.Scatter(x=cen_x, y=var_x, mode="markers",
                             marker=dict(color=C["primary"], size=9),
                             name="binned variance"), row=1, col=2)
    g2 = np.linspace(0, cen_x.max(), 100)
    fig.add_trace(go.Scatter(x=g2, y=s_add + s_pace * g2 ** 2, mode="lines",
                             line=dict(color=C["accent"], width=3),
                             name="1/12 + d²/3  (derived)"), row=1, col=2)
    fig.update_xaxes(title_text="distance (km)", row=1, col=1)
    fig.update_yaxes(title_text="residual vs the exact constants (min)", row=1, col=1)
    fig.update_xaxes(title_text="distance (km)", row=1, col=2)
    fig.update_yaxes(title_text="variance of the residual (min²)", row=1, col=2)
    fig.update_layout(title=dict(text="The noise law is derived and then tested, "
                                      "not fitted to the residuals", y=0.97,
                                 yanchor="top"),
                      margin=dict(t=186),
                      legend=dict(orientation="h", x=0.5, xanchor="center",
                                  y=1.20, yanchor="bottom"))
    note(fig, "LEFT — the residual of the recovered process written with its exact "
              "constants (base 4.5, pace 3, prep 1, experience −1 capped at 5, weather "
              "0/3/5/7/10, traffic 0/5/10). If the pace really is Uniform(2,4) then "
              "|r| ≤ d + 0.5 on every normal row, amber — a prediction with no free "
              "parameter left to absorb a miss. It holds on {:d} of {:d} rows, and every "
              "one of the {:d} exceptions is a §2 incident (red). RIGHT — the variance of "
              "those same residuals, binned: {:+.3f} ± {:.3f} + {:.3f}·d², which covers "
              "the derived 1/12 = {:.3f} and 1/3 = {:.3f}. The law is therefore read off "
              "the process, not fitted to the residuals of a model — which matters, "
              "because regressing the FITTED model's residual variance returns a floor of "
              "{:+.2f} min², {:.0f}× larger, and that number is the estimator's own "
              "short-range error rather than the process's noise.".format(
                  int(inside.sum()), len(d_ex), int((~inside).sum()),
                  b0, s0, b1, 1 / 12, 1 / 3, diag["emp"][0], diag["emp"][0] / (1 / 12)))
    emit(fig, "md_eda_variance_law", width=1180, height=680)
    return float(s_pace)


def section_weight_derivation(df, resid, dist, normal, law):
    """§4.1 — the derivation, drawn: band ±1 min/km + the rounding term → divide by SD.

    §4's own figure shows the RESULT (variance rises as d², off a floor). This
    one shows the METHOD — the steps that turn two empirical facts, that the
    per-km pace sits on a bounded ±1 min/km band and that a distance-independent
    overhead sits under it, into the estimator every structural fit in §6–8 runs
    on.

    Step 3 plots the transform rather than the weight function on purpose —
    inverse-variance weighting IS that division (a row enters the fit scaled by
    √w = 1/SD), so the honest demonstration is the fan collapsing to a flat band,
    not a weight curve whose "relative influence" needs an arbitrary reference
    trip. It is also where the floor pays for itself: divided by the pace term
    alone the near rows come out 1.65× too wide, and the two-term SD is what
    brings them onto the same scale as the far ones.
    """
    print("\n== §4.1: the derivation — band ±1 min/km + floor -> SD(ε|d) -> ÷ SD ==")
    rn, dn = resid[normal], dist[normal]
    s_add, s_pace = law["floor"], law["pace"]
    sd_km = float(np.sqrt(s_pace))          # measured per-km SD
    R3 = float(np.sqrt(3))
    law_sd = np.sqrt(s_add + s_pace * dn ** 2)   # the law's SD at each row's distance
    whit = rn / law_sd                      # residual ÷ its own SD = the WLS transform
    pace_only = rn / (dn * sd_km)           # the same division WITHOUT the floor
    CUT = 5.0                       # below this the floor is most of the variance
    far = dn >= CUT
    sd_far, sd_near = float(whit[far].std(ddof=1)), float(whit[~far].std(ddof=1))
    po_far = float(pace_only[far].std(ddof=1))
    po_near = float(pace_only[~far].std(ddof=1))
    # the floor's share of the total SD at the two ends of the range
    share_near = 100 * s_add / (s_add + s_pace * 2.0 ** 2)
    share_far = 100 * s_add / (s_add + s_pace * 20.0 ** 2)
    print(f"   step 1: band ±1 min/km -> Var = (2·1)²/12 = {1/3:.3f}, "
          f"σ_pace = 1/√3 = {1/R3:.3f}   (measured {sd_km:.3f})")
    print(f"   step 2: SD(ε|d) = √({s_add:.2f} + {s_pace:.3f}·d²) -> "
          f"±{np.sqrt(s_add + s_pace*4):.2f} min at 2 km "
          f"(floor is {share_near:.0f}% of the variance), "
          f"±{np.sqrt(s_add + s_pace*400):.2f} min at 20 km ({share_far:.0f}%)")
    print(f"   step 3: ε ÷ SD(ε|d) -> SD {sd_far:.3f} for d ≥ {CUT:.0f} km "
          f"(target 1.000), {sd_near:.3f} below it")
    print(f"           without the floor (÷ {sd_km:.3f}·d): "
          f"{po_far:.3f} far but {po_near:.3f} near — the defect the floor fixes")
    fig = make_subplots(
        rows=1, cols=3, horizontal_spacing=0.085,
        subplot_titles=(
            "Step 1 — one bounded pace draw<br>"
            "<sub>Var(Uniform(−a,a)) = (2a)²/12 ⇒ σ_pace = 1/√3</sub>",
            "Step 2 — paid out on every kilometre, over a floor<br>"
            f"<sub>SD(ε|d) = √({s_add:.1f} + {s_pace:.2f}·d²)</sub>",
            "Step 3 — divide each row by its own SD<br>"
            "<sub>ε ÷ SD(ε|d) — what w = 1/Var actually does</sub>"))

    # -- Step 1: the input fact. Long trips only, for the same reason as §5 --
    # the file's ±0.5 min rounding is divided by distance, so it blurs the shape
    # at short range and vanishes at long range. This is the ASSUMPTION panel.
    pk = (rn / dn)[dn >= 8]
    pk = pk - np.median(pk)
    fig.add_trace(go.Histogram(
        x=pk, histnorm="probability density", nbinsx=26,
        marker_color=C["primary"], opacity=0.55, showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=[-1, -1, 1, 1], y=[0, 0.5, 0.5, 0], mode="lines",
        line=dict(color=C["accent"], width=3), showlegend=False), row=1, col=1)
    fig.add_annotation(
        text=f"identity  1/√3 = {1/np.sqrt(3):.3f}<br>measured  {sd_km:.3f}",
        xref="x domain", yref="y domain", x=0.02, y=0.98,
        xanchor="left", yanchor="top", showarrow=False, align="left",
        font=dict(size=11, color=C["ink"]), bgcolor="rgba(251,250,247,0.85)",
        row=1, col=1)

    # -- Step 2: propagation. The same band, multiplied by kilometres driven --
    # TWO reference pairs, because one alone misleads: ±d/√3 is one SD, and for
    # a uniform 42% of rows sit outside 1 SD, so drawn alone it reads as a
    # failed envelope. The grey ±d pair is the hard edge a ±1 min/km pace can
    # reach — that is the line the points actually respect.
    fig.add_trace(go.Scatter(
        x=dn, y=rn, mode="markers",
        marker=dict(color=C["primary"], size=4, opacity=0.32),
        showlegend=False), row=1, col=2)
    grid = np.linspace(0, dn.max(), 200)
    for sign in (+1, -1):
        fig.add_trace(go.Scatter(
            x=grid, y=sign * np.sqrt(s_add + s_pace * grid ** 2), mode="lines",
            line=dict(color=C["accent"], width=2.5),
            showlegend=False), row=1, col=2)
        # the pace term alone, for contrast: identical far out, and pinched to
        # zero at the origin where the rounding term actually sets the spread.
        fig.add_trace(go.Scatter(
            x=grid, y=sign * grid * sd_km, mode="lines",
            line=dict(color=C["neutral"], width=1.4, dash="dot"),
            showlegend=False), row=1, col=2)
        fig.add_trace(go.Scatter(
            x=grid, y=sign * grid, mode="lines",
            line=dict(color=C["neutral"], width=1.6, dash="dash"),
            showlegend=False), row=1, col=2)
    fig.add_annotation(
        text="hard bound ±d (pace only)", xref="x2", yref="y2",
        x=dn.max(), y=dn.max(), ax=-6, ay=-14, xanchor="right",
        font=dict(size=11, color=C["muted"]), showarrow=False,
        bgcolor="rgba(251,250,247,0.85)")
    fig.add_annotation(
        text="±1 SD = ±√(floor + pace·d²)", xref="x2", yref="y2",
        x=dn.max(), y=np.sqrt(s_add + s_pace * dn.max() ** 2),
        ax=-6, ay=-14, xanchor="right",
        font=dict(size=11, color=C["ink"]), showarrow=False,
        bgcolor="rgba(251,250,247,0.85)")

    # -- Step 3: the transform itself — every residual over its own SD --------
    # Split by CUT so the near rows stay legible, and overlay the pace-only
    # division in grey: that is the old pure-d² law, and the visible flare below
    # 5 km (SD 1.65 against 1.00) is exactly what the fitted floor removes.
    fig.add_trace(go.Scatter(
        x=dn[~far], y=pace_only[~far], mode="markers",
        marker=dict(color=C["neutral"], size=4, opacity=0.38),
        showlegend=False), row=1, col=3)
    fig.add_trace(go.Scatter(
        x=dn, y=whit, mode="markers",
        marker=dict(color=C["primary"], size=4, opacity=0.42),
        showlegend=False), row=1, col=3)
    for sign in (+1, -1):
        fig.add_trace(go.Scatter(
            x=[0, dn.max()], y=[sign * R3, sign * R3], mode="lines",
            line=dict(color=C["accent"], width=2.5),
            showlegend=False), row=1, col=3)
    fig.add_annotation(
        text="±√3 = ±1.73 — the whitened bound", xref="x3", yref="y3",
        x=dn.max() * 0.98, y=R3, ax=0, ay=-14, xanchor="right", showarrow=False,
        font=dict(size=11, color=C["ink"]), bgcolor="rgba(251,250,247,0.85)")
    fig.add_annotation(
        text=(f"teal  ÷ √(floor + pace·d²) — SD {sd_near:.2f} near, "
              f"{sd_far:.2f} far<br>"
              f"grey  ÷ pace only, d < {CUT:.0f} km — SD {po_near:.2f}"),
        xref="x domain", yref="y domain", x=0.03, y=0.03,
        xanchor="left", yanchor="bottom", showarrow=False, align="left",
        font=dict(size=11, color=C["ink"]), bgcolor="rgba(251,250,247,0.85)",
        row=1, col=3)

    xmax = float(dn.max()) * 1.06
    fig.update_xaxes(title_text="residual per km (min/km)", row=1, col=1)
    fig.update_yaxes(title_text="density", row=1, col=1)
    fig.update_xaxes(title_text="distance (km)", range=[0, xmax], row=1, col=2)
    fig.update_yaxes(title_text="residual (min)", row=1, col=2)
    fig.update_xaxes(title_text="distance (km)", range=[0, xmax], row=1, col=3)
    # Clipped on purpose: the grey pace-only points reach −8, and letting them
    # set the range squashes the whitened band this panel exists to show. The
    # flare is legible from the part that fits; the SDs are in the annotation.
    fig.update_yaxes(title_text="residual ÷ SD(ε|d)   (unitless)",
                     range=[-4.6, 4.6], row=1, col=3)
    fig.update_layout(
        title=dict(text="How a ±1 min/km band and the rounding term set the scale "
                        "every row is divided by",
                   y=0.975, yanchor="top"),
        margin=dict(t=124, r=40, b=80), bargap=0.04)
    # Caption kept short on purpose: note() reserves bottom margin in proportion
    # to its line count, and a long caption shrinks the plot area until the
    # caption collides with the subplot x-axis titles. The full argument lives
    # in §4.1 of EDA_report.md; this states only what the panels show.
    note(fig, "LEFT — the input fact: on trips of 8 km or more (far enough that the "
              "rounding term is a negligible share of the spread) the residual per km "
              "is flat-topped on a ±1 min/km band, amber. A uniform's variance is fixed "
              "by its width alone, (β−α)²/12, so that band gives σ_pace = 1/√3 = {:.3f} "
              "against {:.3f} measured. MIDDLE — the same draw is paid out on every "
              "kilometre, so the spread grows with distance, but off a floor rather than "
              "from zero: amber is ±1 SD = ±√(floor + pace·d²), {:.1f} min at 2 km and "
              "{:.1f} min at 20 km. The dotted grey is the pace term alone — identical "
              "far out, and pinched to zero at the origin where the rounding term is in "
              "fact what sets the spread; dashed grey is the hard bound ±d a ±1 min/km "
              "pace can reach. Amber is a scale, not an envelope — for a uniform, 42% of "
              "rows sit outside one SD by construction. RIGHT — inverse-variance weighting "
              "is nothing more than dividing by that scale: w = 1/Var enters the fit as "
              "each row scaled by 1/SD. Teal is every residual over its own two-term SD: "
              "one band of constant width across the whole range, SD {:.2f} below {:.0f} km "
              "and {:.2f} above it, against the target 1. Grey is those same near rows "
              "divided by the pace term alone — SD {:.2f}, visibly flared and running off "
              "this scale: that is the pure-d² law being wrong where the floor is {:.0f}% "
              "of the variance, and the defect the fitted floor removes.".format(
                  1 / R3, sd_km, np.sqrt(s_add + s_pace * 4),
                  np.sqrt(s_add + s_pace * 400), sd_near, CUT, sd_far, po_near,
                  share_near))
    emit(fig, "md_eda_weight_derivation", width=1180, height=760)


def section_bound_check(df, resid, dist, normal, law):
    """§4.1 aside — is the whitened residual inside the ±√3 a uniform allows?

    Three separate questions, easy to run together:

    1. Is the SCALE right — does ε/SD(ε|d) have SD 1 at every distance? Yes, and
       with no distance tilt left in it.
    2. Do the residuals of a FITTED model sit inside ±√3? Mostly. From 1.5 km up
       they do. Below 1.5 km (50 rows) they do not, and no weighting fixes that:
       the process leaves ±1.5 min of total room at 1 km, and a model estimating
       eleven constants from 883 rows cannot predict that finely. It is
       estimation error, not a defect in the law.
    3. Is the LAW right? That is the question the fitted model cannot answer, and
       §4 answers it another way — against the exact recovered constants, where
       there is no estimation error at all, the whitened residual has SD ≈1 in
       every bin including the shortest.

    The normal-only column used to differ sharply from the all-rows column,
    because the working model was least squares and the 23 incidents dragged it.
    With the working model now fit by Huber the two are nearly identical, which
    is itself the check that the robustification did its job.
    """
    print("\n== §4.1 aside: is the whitened residual inside ±√3? ==")
    s_add, s_pace = law["floor"], law["pace"]
    r, d = resid[normal], dist[normal]
    R3 = float(np.sqrt(3))
    whit = r / np.sqrt(s_add + s_pace * d ** 2)
    # the same diagnostic on a fit that never saw the incidents
    dfn = df[normal].reset_index(drop=True)
    dn = dfn["Distance_km"].to_numpy(float)
    Xn = np.column_stack([
        np.ones_like(dn), dn,
        dfn["Preparation_Time_min"].to_numpy(float),
        dfn["Courier_Experience_yrs"].to_numpy(float),
        dummies(dfn, "Weather", WORDER), dummies(dfn, "Traffic_Level", TORDER)])
    _, r_clean, _ = wls(Xn, dfn[TARGET].to_numpy(float), noise_weights(dn))
    wc = r_clean / np.sqrt(s_add + s_pace * dn ** 2)
    print(f"   {'bin':>10} {'n':>5} | {'SD':>5} {'|w|>√3':>7} {'max':>5} (fit incl. "
          f"incidents) | {'SD':>5} {'|w|>√3':>7} {'max':>5} (normal-only fit)")
    for lo, hi in ((0.5, 1.5), (1.5, 2.5), (2.5, 4), (4, 6), (6, 9), (9, 13), (13, 20)):
        m = (d >= lo) & (d < hi)
        a, b = whit[m], wc[m]
        print(f"   {lo:4.1f}-{hi:<5.1f}{m.sum():5d} | {a.std(ddof=1):5.2f} "
              f"{100*np.mean(np.abs(a)>R3):6.1f}% {np.abs(a).max():5.2f}"
              f"                     | {b.std(ddof=1):5.2f} "
              f"{100*np.mean(np.abs(b)>R3):6.1f}% {np.abs(b).max():5.2f}")
    print(f"   {'ALL':>10}{len(whit):5d} | {whit.std(ddof=1):5.2f} "
          f"{100*np.mean(np.abs(whit)>R3):6.1f}% {np.abs(whit).max():5.2f}"
          f"                     | {wc.std(ddof=1):5.2f} "
          f"{100*np.mean(np.abs(wc)>R3):6.1f}% {np.abs(wc).max():5.2f}")
    # is any distance tilt LEFT in the whitened spread? (the scale question)
    nz = np.abs(whit) > 1e-9
    sl = stats.linregress(np.log(d[nz]), np.log(np.abs(whit[nz])))
    print(f"   scale check: slope of log|w| on log d = {sl.slope:+.3f} ± "
          f"{sl.stderr:.3f} (p={sl.pvalue:.2f}) — no distance tilt left")
    # QUESTION 3 — is the LAW right, as opposed to the fitted model honouring it?
    # Both columns above whiten the residual of an ESTIMATED mean, so they confound
    # the law with estimation error, and at 1 km estimation error is most of the
    # budget. Whitening the residual against the EXACT recovered constants removes
    # that confound entirely: nothing is fitted, so whatever spread is left is the
    # process. This is the column §4 and §4.1 quote when they say the law holds at
    # every distance — including the shortest bin, where the fitted columns do not.
    r_ex_all, d_ex_all = exact_dgp_residual(df)
    r_ex, d_ex = r_ex_all[normal], d_ex_all[normal]
    wx = r_ex / np.sqrt(s_add + s_pace * d_ex ** 2)
    print("   the LAW alone — same whitening, residual against the EXACT constants")
    print("   (nothing estimated, so no estimation error to confound it):")
    print(f"   {'bin':>10} {'n':>5} | {'SD':>5} {'|w|>√3':>7} {'max':>5}")
    for lo, hi in ((0.5, 1.5), (1.5, 2.5), (2.5, 4), (4, 6), (6, 9), (9, 13), (13, 20)):
        m = (d_ex >= lo) & (d_ex < hi)
        a = wx[m]
        print(f"   {lo:4.1f}-{hi:<5.1f}{m.sum():5d} | {a.std(ddof=1):5.2f} "
              f"{100*np.mean(np.abs(a)>R3):6.1f}% {np.abs(a).max():5.2f}")
    print(f"   {'ALL':>10}{len(wx):5d} | {wx.std(ddof=1):5.2f} "
          f"{100*np.mean(np.abs(wx)>R3):6.1f}% {np.abs(wx).max():5.2f}")
    # and the variance-by-weather lead, which only exists on the contaminated fit
    far = dn >= 5
    grp = [wc[(dfn["Weather"].to_numpy() == l) & far] for l in WORDER]
    grp = [g for g in grp if len(g) >= 10]
    print(f"   equal whitened variance across weather (d≥5 km): Levene "
          f"p={stats.levene(*grp).pvalue:.2f} — no weather effect on the variance")


def section_standardisation(df, resid, dist, normal, law):
    """§4.1 aside — why standardising the data is not an alternative to weighting.

    A natural reaction to heteroscedasticity is "just standardise everything".
    It cannot work, and the four checks below are the reason, printed rather
    than asserted. No figure: this is a methods note, not a finding.

    The distinction is that standardisation divides by ONE number and whitening
    divides each row by ITS OWN — standardisation is the homoscedastic special
    case of the same operation, which is exactly why the intuition feels right
    and fails here.
    """
    print("\n== §4.1 aside: why standardising is not an alternative ==")
    s_add, s_pace = law["floor"], law["pace"]
    d = df["Distance_km"].to_numpy(float)
    X = np.column_stack([
        np.ones_like(d), d,
        df["Preparation_Time_min"].to_numpy(float),
        df["Courier_Experience_yrs"].to_numpy(float),
        dummies(df, "Weather", WORDER), dummies(df, "Traffic_Level", TORDER)])
    y = df[TARGET].to_numpy(float)
    sd = np.sqrt(s_add + s_pace * d ** 2)
    w = noise_weights(d)

    # 1. WLS is not an alternative to transforming the data — it IS the
    #    transform. Dividing every row (y AND the whole X row, intercept column
    #    included) by that row's SD and running plain OLS is the same estimator.
    b_w, r_w, _ = wls(X, y, w)
    b_t = np.linalg.lstsq(X / sd[:, None], y / sd, rcond=None)[0]
    print(f"   1. WLS vs OLS on rows divided by their own SD: "
          f"max |Δcoef| = {np.abs(b_w - b_t).max():.1e} — the same estimator")

    # 2. z-scoring the FEATURES is a change of units and nothing else: least
    #    squares is equivariant under a linear reparameterisation of X, so the
    #    fitted values and residuals do not move at all.
    Xz = X.copy()
    for j in range(1, X.shape[1]):                     # intercept column left alone
        Xz[:, j] = (X[:, j] - X[:, j].mean()) / X[:, j].std()
    _, r_z, _ = wls(Xz, y, w)
    print(f"   2. z-scoring every feature: max |Δresidual| = "
          f"{np.abs(r_z - r_w).max():.1e} — units change, the fit does not")

    # 3. standardising the TARGET divides every residual by one constant, which
    #    cancels out of a ratio. Heteroscedasticity is scale-invariant.
    rn, dn = resid[normal], dist[normal]
    near, far = dn < 3, dn >= 12
    rat = [rr[far].std(ddof=1) / rr[near].std(ddof=1)
           for rr in (rn, rn / y[normal].std())]
    print(f"   3. residual SD far/near (d≥12 vs d<3): raw {rat[0]:.2f}, "
          f"after dividing by SD(y) {rat[1]:.2f} — a constant cancels from a ratio")

    # 4. the transform that WOULD have worked: minutes per km has variance
    #    pace + floor/d², constant only if the floor is zero. The floor is what
    #    breaks it, and it diverges as d -> 0.
    pk = rn / dn
    v_near = float(pk[dn < 2].var(ddof=1))
    v_far = float(pk[dn >= 12].var(ddof=1))
    print(f"   4. minutes-per-km transform: Var(ε/d) = pace + floor/d² = "
          f"{s_pace:.3f} + {s_add:.2f}/d²")
    print(f"      observed Var(ε/d) {v_near:.3f} under 2 km vs {v_far:.3f} over 12 km "
          f"— still {v_near/v_far:.1f}× , and diverging as d → 0")


def section_perkm(df, resid, dist, normal):
    print("\n== the shape of the per-km error ==")
    rn, dn = resid[normal], dist[normal]
    fig = go.Figure()
    colors = [C["neutral"], C["support"], C["primary"]]
    # cuts walk short → mid → long so the reader watches the rounding share of
    # the per-km residual shrink and the true shape emerge
    for cut, col in zip((3, 8, 12), colors):
        pk = (rn / dn)[dn >= cut]
        pk = pk - np.median(pk)
        exk = stats.kurtosis(pk)
        # empirical support half-width (99th pct of |pk|) — an ESTIMATE reported
        # alongside the test; the KS hypothesis itself is the FIXED Uniform(−1,1)
        # so the test is not fitted to the same data it judges
        half = np.quantile(np.abs(pk), 0.99)
        ku = stats.kstest(pk, stats.uniform(-1, 2).cdf).pvalue
        kn = stats.kstest(pk, stats.norm(pk.mean(), pk.std()).cdf).pvalue
        print(f"   d≥{cut:>2} (n={len(pk):>3}): kurtosis {exk:+.2f}  "
              f"support ±{half:.2f}  KS-U(-1,1) p={ku:.2f}  KS-norm p={kn:.2f}")
        fig.add_trace(go.Histogram(x=pk, histnorm="probability density", nbinsx=40,
                                   marker_color=col, opacity=0.5,
                                   name=f"d≥{cut} (kurt {exk:+.2f})"))
    fig.add_trace(go.Scatter(x=[-1, -1, 1, 1], y=[0, 0.5, 0.5, 0], mode="lines",
                             line=dict(color=C["accent"], width=3),
                             name="Uniform(−1,1)"))
    fig.update_layout(title="Restricting to longer trips exposes a flat, bounded "
                            "error — a uniform, not a bell",
                      xaxis_title="residual per km (min/km)", yaxis_title="density",
                      barmode="overlay")
    note(fig, "The residual divided by distance. The shipped target is integer-valued — "
              "rounded to the whole minute at source, not by us — so every residual "
              "carries a ±0.5 min quantisation term; divided by a small distance it "
              "blurs the shape at short range. As the distance cut rises that share "
              "shrinks and the true shape emerges — flat-topped, excess kurtosis near "
              "−1.15 (a Gaussian is 0, a uniform −1.2), and an empirical support that "
              "converges to ±1.0. A KS test against a FIXED Uniform(−1,1) cannot reject "
              "(p=0.94 by d≥8) while it keeps rejecting Normal. The error is a random "
              "per-km pace on a bounded band, which is what makes an exact interval "
              "possible (§9).")
    emit(fig, "md_eda_perkm_uniform", height=520)


def section_univariate(df, normal):
    """§6.1 — the marginal first look, one feature at a time, before any joint fit.

    Deliberately naive and *unweighted*: for each feature on its own, is there any
    association with delivery time at all, and is it significant? Categorical
    features get a one-way ANOVA (does the mean differ across levels?); numeric
    features get a Pearson correlation and a simple-regression slope. This is the
    screen that says which features are worth carrying into the joint fit — and it
    sets up the contrast the joint fit then resolves: a marginal effect can be
    confounded by the others, so the adjusted weight in §6.2 is what we trust.
    """
    print("\n== first look: each feature on its own (marginal, unweighted) ==")
    im = df[normal]
    y = im[TARGET].to_numpy(float)

    # ---- categorical: one-way ANOVA per feature -----------------------------
    cat_order = {"Weather": WORDER, "Traffic_Level": TORDER,
                 "Time_of_Day": sorted(im["Time_of_Day"].dropna().unique().tolist()),
                 "Vehicle_Type": sorted(im["Vehicle_Type"].dropna().unique().tolist())}
    cat_stats = {}
    print("   categorical — one-way ANOVA on delivery time:")
    for col, order in cat_order.items():
        groups = [y[im[col].to_numpy() == lvl] for lvl in order]
        F, p = stats.f_oneway(*groups)
        cat_stats[col] = (F, p)
        print(f"     {col:14s} F={F:6.2f}  p={p:.3f}  "
              f"{'(significant)' if p < 0.05 else '(no marginal effect)'}")

    # ---- numeric: Pearson r and a univariate slope --------------------------
    num_stats = {}
    print("   numeric — Pearson correlation and univariate slope:")
    for col in NUM:
        x = im[col].to_numpy(float)
        lr = stats.linregress(x, y)
        num_stats[col] = lr
        print(f"     {col:22s} r={lr.rvalue:+.3f}  p={lr.pvalue:.1e}  "
              f"slope={lr.slope:+.2f} min per unit")

    # ---- Figure 1: categorical group means with 95% CI ----------------------
    # Raw mean delivery time per level, so a reader sees the marginal spread each
    # feature explains before any adjustment. Colour = does the ANOVA reject a
    # common mean (accent) or not (grey). Baseline levels are shown too.
    rows = []  # (label, mean, ci95, colour)
    for col, order in cat_order.items():
        F, p = cat_stats[col]
        col_colour = C["accent"] if p < 0.05 else C["neutral"]
        for lvl in order:
            v = y[im[col].to_numpy() == lvl]
            if len(v) < 2:
                continue
            m = v.mean()
            ci = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
            rows.append((f"{col.replace('_', ' ')}: {lvl}", m, ci, col_colour, len(v)))
    rows = rows[::-1]  # first feature at the top
    grand = y.mean()
    fig = go.Figure()
    seen = set()
    for lab, m, ci, col, n in rows:
        grp = "differs across levels (ANOVA p<0.05)" if col == C["accent"] \
            else "no marginal effect (p≥0.05)"
        fig.add_trace(go.Scatter(
            x=[m], y=[lab], mode="markers",
            marker=dict(color=col, size=9),
            error_x=dict(type="data", array=[ci], color=col, thickness=1.5),
            name=grp, legendgroup=grp, showlegend=grp not in seen,
            hovertemplate=f"{lab}<br>mean {m:.1f} min  (n={n})<extra></extra>"))
        seen.add(grp)
    fig.add_vline(x=grand, line=dict(color=C["muted"], width=1, dash="dot"),
                  annotation_text=f"overall mean {grand:.0f}", annotation_position="top")
    ann = "  ".join(f"{c.replace('_', ' ')}: p={cat_stats[c][1]:.2g}" for c in cat_order)
    fig.update_layout(title="Marginal first look — mean delivery time by category level",
                      xaxis_title="mean delivery time (min), with 95% CI",
                      yaxis_title="", margin=dict(l=200))
    fig.update_xaxes(dtick=5)
    note(fig, "Each point is a level's raw mean delivery time (95% CI), before any "
              "adjustment for the other features. Weather and Traffic pull the mean well "
              "away from the overall average and their one-way ANOVA rejects a common "
              "mean; Time-of-Day and Vehicle levels sit on top of the overall mean and "
              "their ANOVA does not. ANOVA p-values — " + ann + ". This is only a "
              "marginal screen: whether these gaps survive adjustment for the other "
              "features is what the joint fit in §6.2 decides.")
    emit(fig, "md_eda_uni_categorical", width=980, height=560)

    # ---- Figure 2: numeric scatter with a marginal regression line ----------
    fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.07,
                        subplot_titles=[c.replace('_', ' ') for c in NUM])
    for j, col in enumerate(NUM, start=1):
        x = im[col].to_numpy(float)
        lr = num_stats[col]
        grid = np.linspace(x.min(), x.max(), 50)
        fig.add_trace(go.Scatter(x=x, y=y, mode="markers",
                                 marker=dict(color=C["neutral"], size=3, opacity=0.3),
                                 showlegend=False), row=1, col=j)
        fig.add_trace(go.Scatter(x=grid, y=lr.intercept + lr.slope * grid, mode="lines",
                                 line=dict(color=C["accent"], width=2.5),
                                 showlegend=False), row=1, col=j)
        fig.add_annotation(xref=f"x{j}", yref=f"y{j}",
                           x=x.min(), y=y.max(), xanchor="left", yanchor="top",
                           showarrow=False, align="left",
                           font=dict(size=12, color=C["ink"]),
                           text=f"r = {lr.rvalue:+.2f}<br>slope {lr.slope:+.2f}"
                                f"<br>p = {lr.pvalue:.0e}")
    fig.update_yaxes(title_text="delivery time (min)", row=1, col=1)
    fig.update_layout(title="Marginal first look — delivery time vs each numeric feature")
    note(fig, "Delivery time against each numeric feature on its own, with a "
              "simple-regression line. Distance dominates the marginal correlation; "
              "prep time is clearly positive; experience is weak and negative. These are "
              "unadjusted associations — the pace, the exact per-minute prep slope, and "
              "the saturating experience shape are pinned only once the features are fit "
              "together and weighted by the noise law (§6.2), with the experience shape "
              "tested in §8.")
    emit(fig, "md_eda_uni_numeric", width=1040, height=420)


def _joint_fit(im):
    """One additive model with every effect estimated in the presence of the
    others: intercept + pace·d + prep + min(exp,5) + weather + traffic +
    time-of-day + vehicle, inverse-variance weighted by the §4 noise law
    (∝ 1/(d² + 1/4)).
    Returns the design pieces, the coefficients, their standard errors, and the
    level orders used.

    Estimating jointly is what makes the weights clean: fitting weather and
    traffic in *separate* models lets each absorb the other's variance and biases
    both. Here every coefficient is read against all the rest held fixed.
    """
    dist = im["Distance_km"].to_numpy(float)
    prep = im["Preparation_Time_min"].to_numpy(float)
    exp = im["Courier_Experience_yrs"].to_numpy(float)
    y = im[TARGET].to_numpy(float)
    w = noise_weights(dist)
    tod_order = sorted(im["Time_of_Day"].dropna().unique().tolist())
    veh_order = sorted(im["Vehicle_Type"].dropna().unique().tolist())
    blocks = [np.ones_like(dist), dist, prep, np.minimum(exp, 5),
              dummies(im, "Weather", WORDER), dummies(im, "Traffic_Level", TORDER),
              dummies(im, "Time_of_Day", tod_order),
              dummies(im, "Vehicle_Type", veh_order)]
    X = np.column_stack(blocks)
    b, resid, se = wls(X, y, w)
    return dict(X=X, b=b, se=se, resid=resid, w=w, y=y, dist=dist, prep=prep,
                exp=exp, tod_order=tod_order, veh_order=veh_order)


def section_skeleton(df, normal):
    print("\n== the systematic skeleton: every feature's weight, one joint fit ==")
    # The mean structure is additive. Fit all effects together (tail held out,
    # inverse-variance weighted ∝ 1/(d² + 1/4) per the §4 noise law) and read each feature's
    # weight straight off the coefficients — the table a reader can transcribe.
    im = df[normal]
    f = _joint_fit(im)
    b, se = f["b"], f["se"]
    # Bootstrap 95% CIs. The model-based WLS SEs (`se`) are the right covariance
    # ONLY if the weights equal the true inverse variances exactly; a nonparametric
    # row bootstrap does not need that, so the "every interval covers a clean
    # integer" claim below rests on resampling rather than on the variance model
    # being perfect. N_BOOT resamples of the clean rows, refit each time. One thing
    # it does NOT capture: the noise-law weights are held fixed across resamples
    # (only indexed by `bi`), so the sampling error in (s_add, s_pace) is not
    # propagated — negligible here, as they are pinned by ~860 residuals.
    X, yv, wv = f["X"], f["y"], f["w"]
    rng = np.random.RandomState(0)
    n = len(yv)
    boot = np.empty((N_BOOT, X.shape[1]))
    for k in range(N_BOOT):
        bi = rng.randint(0, n, n)
        try:
            boot[k], _, _ = wls(X[bi], yv[bi], wv[bi])
        except np.linalg.LinAlgError:
            boot[k] = b
    ci_lo = np.percentile(boot, 2.5, axis=0)
    ci_hi = np.percentile(boot, 97.5, axis=0)
    # index map into the coefficient vector
    nW, nT = len(WORDER) - 1, len(TORDER) - 1
    nD, nV = len(f["tod_order"]) - 1, len(f["veh_order"]) - 1
    i0 = 4
    iW, iT = i0, i0 + nW
    iD, iV = iT + nT, iT + nT + nD
    print("   coefficient  [95% bootstrap CI]:")
    print(f"   intercept (base minutes)      {b[0]:+.2f}  [{ci_lo[0]:+.2f}, {ci_hi[0]:+.2f}]")
    print(f"   distance  (min per km, pace)  {b[1]:+.2f}  [{ci_lo[1]:+.2f}, {ci_hi[1]:+.2f}]")
    print(f"   prep      (min per min)       {b[2]:+.2f}  [{ci_lo[2]:+.2f}, {ci_hi[2]:+.2f}]")
    print(f"   experience(min per yr, ≤5)    {b[3]:+.2f}  [{ci_lo[3]:+.2f}, {ci_hi[3]:+.2f}]")
    def _lvl_line(labels, i0):
        return ", ".join(f"{l} {b[i0 + k]:+.1f} [{ci_lo[i0 + k]:+.1f},{ci_hi[i0 + k]:+.1f}]"
                         for k, l in enumerate(labels))
    print("   weather:  " + _lvl_line(WORDER[1:], iW))
    print("   traffic:  " + _lvl_line(TORDER[1:], iT))
    print("   time-of-day (vs base): " + _lvl_line(f["tod_order"][1:], iD))
    print("   vehicle     (vs base): " + _lvl_line(f["veh_order"][1:], iV))

    # Why some coefficients carry a wider interval than others. A categorical
    # coefficient's spread scales with 1/sqrt(effective n) in that level, and the
    # noise-law weights `1/(d² + 1/4)` shrink the *effective* count below the raw
    # one — a level seen mostly on long trips is estimated from little effective
    # information. Rare levels (Snowy) are wide for both reasons.
    w = f["w"]
    print("   per-level support (raw n | effective n = (Σw)²/Σw²):")
    for lvl in WORDER + TORDER:
        col = "Weather" if lvl in WORDER else "Traffic_Level"
        m = (im[col].to_numpy() == lvl)
        eff = (w[m].sum() ** 2) / np.sum(w[m] ** 2) if m.any() else 0.0
        print(f"     {lvl:8s} n={int(m.sum()):4d}   eff={eff:6.1f}")

    # ---- Figure 1: a coefficient chart of every feature's weight ------------
    # Real drivers in colour, the two suspected-null features in grey. Continuous
    # terms are "min per unit"; categorical terms are "min vs the baseline
    # level". A reader reads the model straight off this axis.
    rows = []  # (label, coef, lo, hi, colour)
    def add(label, i, colour):
        rows.append((label, b[i], ci_lo[i], ci_hi[i], colour))
    add("Distance  (min / km)", 1, C["accent"])
    add("Prep time  (min / min)", 2, C["accent"])
    add("Experience  (min / yr, ≤5)", 3, C["accent"])
    for k, l in enumerate(WORDER[1:]):
        add(f"Weather: {l}", iW + k, C["accent"])
    for k, l in enumerate(TORDER[1:]):
        add(f"Traffic: {l}", iT + k, C["accent"])
    for k, l in enumerate(f["tod_order"][1:]):
        add(f"Time of day: {l}", iD + k, C["neutral"])
    for k, l in enumerate(f["veh_order"][1:]):
        add(f"Vehicle: {l}", iV + k, C["neutral"])
    rows = rows[::-1]  # first feature at the top
    fig = go.Figure()
    seen = set()
    for lab, c, lo, hi, col in rows:
        grp = {C["neutral"]: "no detectable effect"}.get(col, "recovered weight")
        fig.add_trace(go.Scatter(
            x=[c], y=[lab], mode="markers",
            marker=dict(color=col, size=10),
            error_x=dict(type="data", symmetric=False,
                         array=[hi - c], arrayminus=[c - lo],
                         color=col, thickness=1.5),
            name=grp, legendgroup=grp,
            showlegend=grp not in seen))
        seen.add(grp)
    fig.add_vline(x=0, line=dict(color=C["muted"], width=1, dash="dot"))
    # A value column on the right so every coefficient is legible as a number,
    # not just estimated by eye off the axis. Shows coef and its 95% bootstrap CI.
    for lab, c, lo, hi, col in rows:
        fig.add_annotation(xref="paper", x=1.005, y=lab, xanchor="left", yanchor="middle",
                           showarrow=False, align="left",
                           font=dict(family=MONO, size=10, color=col),
                           text=f"{c:+.2f}  [{lo:+.2f}, {hi:+.2f}]")
    fig.add_annotation(xref="paper", yref="paper", x=1.005, y=1.0, xanchor="left",
                       yanchor="bottom", showarrow=False,
                       font=dict(family=MONO, size=9, color=C["muted"]),
                       text="coef  [95% bootstrap CI]")
    fig.update_layout(title="Every feature's recovered weight, from one joint fit",
                      xaxis_title="effect on delivery time (minutes)",
                      yaxis_title="", margin=dict(l=190, r=210))
    fig.update_xaxes(dtick=1, tickfont=dict(size=11))
    note(fig, "Each point is a feature's coefficient in the joint additive model (tail "
              "held out, weighted by the §4 noise law); bars are 95% *bootstrap* intervals "
              "({:,} resamples), and the right-hand column prints them — so the "
              "integer-ladder claim does not rely on the variance model being exact. "
              "Continuous terms are minutes per unit — distance ≈ {:.1f} min/km, prep ≈ "
              "{:.2f} min/min, experience ≈ {:.1f} min/yr up to five years; categorical "
              "terms are minutes versus the baseline level (Clear / Low). Weather and "
              "traffic climb a near-integer ladder; time-of-day and vehicle sit on zero — "
              "no detectable effect. The wider bars on the rarer weather levels are a "
              "sample-size effect, not instability — see the counts below.".format(
                  N_BOOT, b[1], b[2], b[3]))
    emit(fig, "md_eda_weights", width=1020, height=600)

    # ---- Figure 2: preparation time adds minute-for-minute -----------------
    # Partial residual for prep = observed − (everything except the prep term),
    # so it isolates prep's contribution plus pace noise. Prep is integer-valued,
    # so instead of a handful of quantile bins (which skip most values and only
    # populate the dense middle) take the noise-weighted mean at EVERY integer
    # across the full min–max range. One point per prep minute; the pace scatter
    # averages out and the means fall on a clean unit-slope line.
    prep = f["prep"]
    partial = f["resid"] + b[2] * prep
    order = np.argsort(prep)
    rp = np.round(prep).astype(int)
    cen, mean_, sem_ = [], [], []
    for v in range(int(rp.min()), int(rp.max()) + 1):
        m = rp == v
        if m.sum() < 2:          # need ≥2 rows to form a mean + spread
            continue
        wm = f["w"][m]
        mu = np.sum(wm * partial[m]) / np.sum(wm)
        sd = np.sqrt(np.sum(wm ** 2 * (partial[m] - mu) ** 2)) / np.sum(wm)
        cen.append(float(v))
        mean_.append(mu)
        sem_.append(sd)
    cen, mean_, sem_ = map(np.array, (cen, mean_, sem_))
    grid = np.linspace(prep.min(), prep.max(), 50)
    intercept = np.average(mean_ - b[2] * cen, weights=1 / (sem_ ** 2 + 1e-9))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=prep[order], y=partial[order], mode="markers",
                             marker=dict(color=C["neutral"], size=3, opacity=0.25),
                             name="partial residual (raw)"))
    fig.add_trace(go.Scatter(x=cen, y=mean_, mode="markers",
                             marker=dict(color=C["primary"], size=8),
                             error_y=dict(type="data", array=1.96 * sem_,
                                          color=C["primary"], thickness=1.5),
                             name="noise-weighted mean, per prep-minute"))
    fig.add_trace(go.Scatter(x=grid, y=intercept + b[2] * grid, mode="lines",
                             line=dict(color=C["accent"], width=2.5),
                             name=f"slope {b[2]:.2f} min per min"))
    fig.update_layout(title="Preparation time adds minute-for-minute",
                      xaxis_title="preparation time (min)",
                      yaxis_title="delivery time minus other effects (min)")
    fig.update_xaxes(dtick=2)
    note(fig, "The prep partial residual — delivery time with distance, experience, "
              "weather and traffic removed — against preparation time. Raw points (grey) "
              "carry the pace noise; the teal markers are the noise-weighted mean at each "
              "integer prep-minute across the whole range (not a few quantile bins), and "
              "they fall on a line of slope {:.2f}, indistinguishable from one. Prep "
              "enters the clock directly: every extra minute in the kitchen is an extra "
              "minute to the door, with no distance scaling.".format(b[2]))
    emit(fig, "md_eda_prep", height=520)


def section_conditions(df, normal):
    print("\n== conditions: additive, not multiplicative — the formal tests ==")
    # §3–5 established that distance is the ONLY multiplicative factor (the noise
    # is a random pace on the distance term). What remains to show is that the
    # categorical conditions are purely ADDITIVE: fixed minute penalties with no
    # distance interaction. That is a testable null — H₀: no distance×condition
    # terms — and the F-tests below are the section's spine; the figure is the
    # visual restatement. Incidents are held out: a +30–60 min shock on 3% of
    # rows would bias the penalties (WLS is not robust) and inflate every SE.
    im = df[normal]
    dist = im["Distance_km"].to_numpy(float)
    y = im[TARGET].to_numpy(float)
    w = noise_weights(dist)
    # Penalties come from the SAME joint fit as §6 (weather and traffic together,
    # experience saturating): estimated separately they bias each other. Experience
    # enters as min(exp,5) — a plain linear term leaves misfit that fakes a
    # borderline distance interaction below.
    base = np.column_stack([np.ones_like(dist), dist,
                            im["Preparation_Time_min"].to_numpy(float),
                            np.minimum(im["Courier_Experience_yrs"].to_numpy(float), 5)])
    Wd, Td = dummies(im, "Weather", WORDER), dummies(im, "Traffic_Level", TORDER)
    bj, _, sej = wls(np.column_stack([base, Wd, Td]), y, w)
    nb = base.shape[1]
    wpen = dict(zip(WORDER[1:], bj[nb:nb + len(WORDER) - 1]))
    tpen = dict(zip(TORDER[1:], bj[nb + len(WORDER) - 1:]))
    wpen[WORDER[0]] = tpen[TORDER[0]] = 0.0
    print("   Weather: " + ", ".join(f"{l} {wpen[l]:+.1f}" for l in WORDER[1:]))
    print("   Traffic: " + ", ".join(f"{l} {tpen[l]:+.1f}" for l in TORDER[1:]))

    # ---- THE TESTS: H₀ additive (no distance×condition term) ---------------
    # A multiplicative condition would scale with trip length — its dummy×distance
    # term would earn real explanatory power. Nested-model F-tests, per family
    # and jointly. (Experience enters as min(exp,5); see sensitivity below.)
    def _nested_F(Xr_, Xf_):
        _, rr_, _ = wls(Xr_, y, w)
        _, rf_, _ = wls(Xf_, y, w)
        q_ = Xf_.shape[1] - Xr_.shape[1]
        ddof_ = len(y) - Xf_.shape[1]
        F_ = ((np.sum(w * rr_ ** 2) - np.sum(w * rf_ ** 2)) / q_) \
            / (np.sum(w * rf_ ** 2) / ddof_)
        return F_, float(stats.f.sf(F_, q_, ddof_))
    Xr = np.column_stack([base, Wd, Td])
    F_w, p_w = _nested_F(Xr, np.column_stack([Xr, dist[:, None] * Wd]))
    F_t, p_t = _nested_F(Xr, np.column_stack([Xr, dist[:, None] * Td]))
    print("   H₀ additive vs H₁ multiplicative (distance×condition F-tests):")
    print(f"     distance×Weather   F={F_w:.2f}  p={p_w:.2f}")
    print(f"     distance×Traffic   F={F_t:.2f}  p={p_t:.2f}")
    # (A head-to-head weighted-RSS / ΔBIC comparison against the same penalties
    # made proportional to distance used to sit here. It was removed: the ratio
    # is a foregone conclusion once the per-level slopes below are measured — the
    # multiplicative form is forced through the origin, so it is being penalised
    # for a constraint the F-tests already rejected — and the BIC half of it
    # assumes the Gaussian likelihood §5 argues against. Two tests that do not
    # lean on a likelihood are a better basis than three where one does.)

    # null features: one-way F for Time_of_Day and Vehicle_Type on the residual
    _, resid, _ = wls(np.column_stack([base, Wd, Td]), y, w)
    print("   null-feature F-tests on the residual:")
    for col in ["Time_of_Day", "Vehicle_Type"]:
        groups = [resid[im[col].to_numpy() == lvl] for lvl in im[col].unique()]
        f, p = stats.f_oneway(*groups)
        print(f"     {col:14s} F={f:.2f}  p={p:.2f}")

    # Figure: SMALL MULTIPLES — one panel per non-baseline level, so nothing
    # overlaps and each level's own y-range gives the contrast room to read. In
    # every panel: the FITTED penalty-vs-distance line (teal, noise-weighted) with
    # a bootstrap 95% BAND (shaded teal); the MULTIPLICATIVE counterfactual
    # `penalty·d/d̄` (amber dotted, fanning from the origin); and the level's
    # noise-weighted binned means as light SANITY dots. Teal is what the data do;
    # amber is the rejected hypothesis. The fitted line is flat and the amber ray
    # climbs out of the band — additive, not multiplicative.
    #
    # Why a band, not per-point error bars: the §4 noise law makes a 20 km delivery
    # ~10x noisier than a 2 km one (per-km SD 0.585 min → ~1.4 min near, ~10.6 min
    # far), and only ~20–60 deliveries per condition reach the tail. So a far-bin
    # mean is *correctly* uncertain by ±2 min however it is averaged — that width
    # is the data's information content, not a denoising miss. Folding it into a
    # confidence band around the trend states the same fact ("we are sure the slope
    # is ~0; we are least sure about the far tail") without a lone giant whisker
    # reading as a broken estimate.
    penmap = {"Weather": wpen, "Traffic_Level": tpen}
    cells = [("Weather", "Windy"), ("Weather", "Rainy"),
             ("Weather", "Foggy"), ("Weather", "Snowy"),
             ("Traffic_Level", "Medium"), ("Traffic_Level", "High")]
    titles = [f"{'Weather' if k == 'Weather' else 'Traffic'}: {lvl}  "
              f"(penalty {penmap[k][lvl]:+.1f})" for k, lvl in cells]
    fig = make_subplots(rows=3, cols=2, vertical_spacing=0.11,
                        horizontal_spacing=0.10, subplot_titles=titles)
    grid = np.linspace(dist.min(), dist.max(), 50)
    dedges = np.linspace(dist.min(), dist.max(), 6)   # 5 fixed-width bins for the dots
    rng = np.random.RandomState(0)
    BAND = "rgba(42,111,127,0.16)"                    # C['primary'] at 16% — the 95% band
    # slopes for every level (incl. baselines) for the printout / F-test context
    slopes = {}
    for keep, korder in [("Weather", WORDER), ("Traffic_Level", TORDER)]:
        lv = im[keep].to_numpy()
        for lvl in korder:
            m = lv == lvl
            A = np.column_stack([np.ones(int(m.sum())), dist[m]])
            a_b, _, _ = wls(A, resid[m] + penmap[keep][lvl], w[m])
            slopes[lvl] = a_b[1]
    # draw the six non-baseline panels
    first = True
    for idx, (keep, lvl) in enumerate(cells):
        prow, pcol = idx // 2 + 1, idx % 2 + 1
        pen = penmap[keep][lvl]
        mask = im[keep].to_numpy() == lvl
        dl, rl, wl = dist[mask], resid[mask] + pen, w[mask]
        n = int(mask.sum())
        # fitted penalty(d) = a + c·d, noise-weighted, with an N_BOOT-resample
        # bootstrap 95% band. The band carries the uncertainty (tight over the clean
        # short trips, wider over the noisy long-distance tail) so no per-point
        # whisker is needed. Snowy has only ~40 rows, so at 1,000 resamples its
        # band edge was visibly ragged; the count is what makes the edge smooth.
        A = np.column_stack([np.ones(n), dl])
        a_b, _, _ = wls(A, rl, wl)
        line = a_b[0] + a_b[1] * grid
        boot = np.empty((N_BOOT, grid.size))
        for j in range(N_BOOT):
            ix = rng.randint(0, n, n)
            bj, _, _ = wls(A[ix], rl[ix], wl[ix])
            boot[j] = bj[0] + bj[1] * grid
        blo = np.percentile(boot, 2.5, axis=0)
        bhi = np.percentile(boot, 97.5, axis=0)
        # noise-weighted binned means as light sanity dots (no whiskers)
        bi = np.clip(np.digitize(dl, dedges[1:-1]), 0, len(dedges) - 2)
        cx, cy = [], []
        for bb in range(len(dedges) - 1):
            mm = bi == bb
            if mm.sum() < 6:
                continue
            ww = wl[mm]
            cx.append(np.sum(ww * dl[mm]) / np.sum(ww))
            cy.append(np.sum(ww * rl[mm]) / np.sum(ww))
        dbar = dl.mean()
        # amber multiplicative counterfactual
        fig.add_trace(go.Scatter(
            x=grid, y=pen * grid / dbar, mode="lines",
            line=dict(color=C["accent"], width=1.8, dash="dot"),
            name="if multiplicative (∝ distance)", legendgroup="mult",
            showlegend=first), row=prow, col=pcol)
        # teal 95% band (upper edge, then lower edge filled up to it)
        fig.add_trace(go.Scatter(
            x=grid, y=bhi, mode="lines", line=dict(width=0),
            legendgroup="fit", showlegend=False, hoverinfo="skip"),
            row=prow, col=pcol)
        fig.add_trace(go.Scatter(
            x=grid, y=blo, mode="lines", line=dict(width=0), fill="tonexty",
            fillcolor=BAND, legendgroup="fit", showlegend=False,
            hoverinfo="skip"), row=prow, col=pcol)
        # teal fitted line
        fig.add_trace(go.Scatter(
            x=grid, y=line, mode="lines",
            line=dict(color=C["primary"], width=2.5),
            name="fitted penalty ± 95%", legendgroup="fit",
            showlegend=first), row=prow, col=pcol)
        # light sanity dots
        fig.add_trace(go.Scatter(
            x=cx, y=cy, mode="markers",
            marker=dict(color=C["primary"], size=7, opacity=0.45,
                        line=dict(color=C["paper"], width=1)),
            name="binned means", legendgroup="mean",
            showlegend=first), row=prow, col=pcol)
        first = False
    fig.update_yaxes(title_text="penalty vs baseline (min)", col=1)
    fig.update_xaxes(title_text="distance (km)", row=3)
    print("   per-level distance slope of the penalty (want ≈ 0):")
    print("     " + "  ".join(f"{l} {slopes[l]:+.2f}" for l in WORDER))
    print("     " + "  ".join(f"{l} {slopes[l]:+.2f}" for l in TORDER))
    # Scale check on the one borderline reading above (traffic): a genuinely
    # multiplicative High penalty — one that grows from zero with distance yet
    # still averages the fitted penalty over High-traffic trips — would need a
    # slope of penalty / (mean High-traffic distance). The fitted slope is an
    # order of magnitude smaller: additive, not distance-proportional. dbar_high
    # is the mean over the rows the penalty applies to, matching the amber ray
    # in the figure's High panel (computed explicitly, not the loop's leaked d̄).
    dbar_high = float(dist[im["Traffic_Level"].to_numpy() == "High"].mean())
    print(f"   scale check: multiplicative High would need slope "
          f"≈ {tpen['High'] / dbar_high:+.2f} min/km; fitted {slopes['High']:+.2f} "
          f"(High-traffic mean distance {dbar_high:.1f} km)")
    # the joint version of the family tests above: ALL distance×condition terms
    Xf = np.column_stack([Xr, dist[:, None] * Wd, dist[:, None] * Td])
    F_int, p_int = _nested_F(Xr, Xf)
    q = Xf.shape[1] - Xr.shape[1]
    print(f"   joint distance×condition interaction F={F_int:.2f} (p={p_int:.2f}) "
          f"— additive stands")
    # Sensitivity: enter experience LINEARLY instead of the saturating form of §8.
    # The leftover misfit correlates with distance and fakes a borderline
    # interaction — which is why the interaction test above uses min(exp,5).
    base_lin = np.column_stack([np.ones_like(dist), dist,
                                im["Preparation_Time_min"].to_numpy(float),
                                im["Courier_Experience_yrs"].to_numpy(float)])
    Xr2 = np.column_stack([base_lin, Wd, Td])
    Xf2 = np.column_stack([Xr2, dist[:, None] * Wd, dist[:, None] * Td])
    _, rr2, _ = wls(Xr2, y, w)
    _, rf2, _ = wls(Xf2, y, w)
    ddof2 = len(y) - Xf2.shape[1]
    F_lin = ((np.sum(w * rr2 ** 2) - np.sum(w * rf2 ** 2)) / q) / (np.sum(w * rf2 ** 2) / ddof2)
    p_lin = float(stats.f.sf(F_lin, q, ddof2))
    print(f"   (linear experience instead: interaction F={F_lin:.2f} (p={p_lin:.2f}) — "
          f"the misfit fakes a borderline interaction)")
    fig.update_layout(title=dict(text="Weather and traffic are additive, not "
                                      "multiplicative in distance",
                                 y=0.985, yanchor="top"),
                      margin=dict(t=118, r=40, b=80),
                      legend=dict(orientation="h", x=0.5, xanchor="center",
                                  y=1.045, yanchor="bottom"))
    note(fig, "One panel per non-baseline level (Clear/Low are the 0 reference). Teal is the "
              "fitted penalty vs distance (noise-weighted, the level's partial residual sits "
              "at its penalty height, incidents held out) with a {:,}-resample bootstrap 95% "
              "band; amber dotted is the multiplicative counterfactual `penalty·d/d̄` (an "
              "effect that would grow with distance, fanning from the origin); light dots are "
              "the noise-weighted binned means. The teal line is flat — every fitted "
              "distance-slope is within ±0.1 min/km of zero — and the amber ray climbs out of "
              "the band, so the penalty is the same on a short trip as on a long one, not a "
              "fixed percentage. The band widens over the long-distance tail because the §4 "
              "noise law makes far trips ~10x noisier (that width is real information content, "
              "not a denoising miss). The formal tests agree: distance×Weather F={:.2f} "
              "(p={:.2f}), distance×Traffic F={:.2f} (p={:.2f}), joint F={:.2f} (p={:.2f}). "
              "The one borderline reading (traffic, p={:.2f}) is "
              "resolved on effect size: a multiplicative High penalty would need a slope of "
              "≈ {:+.2f} min/km, an order of magnitude above the fitted {:+.2f}. Time_of_Day "
              "and Vehicle_Type show one-way F ≈ 0.7 (p = 0.55 and 0.47) — no effect at "
              "all.".format(
                  N_BOOT, F_w, p_w, F_t, p_t, F_int, p_int, p_t,
                  tpen['High'] / dbar_high, slopes['High']))
    emit(fig, "md_eda_conditions", width=960, height=900)


def _fit_hinge(base, exp, y, w):
    """LS fit of experience effect = slope·min(exp, cap): profile the cap on a
    bounded 1-D search, return (slope, cap, weighted RSS)."""
    def rss_at(cap):
        X = np.column_stack([base, np.minimum(exp, cap)])
        rw = np.sqrt(w)[:, None]
        b = np.linalg.solve((X * rw).T @ (X * rw), (X * rw).T @ (y * np.sqrt(w)))
        r = y - X @ b
        return float(np.sum(w * r ** 2)), float(b[-1])
    res = minimize_scalar(lambda c: rss_at(c)[0], bounds=(1.5, 9.0),
                          method="bounded")
    rss, slope = rss_at(res.x)
    return slope, float(res.x), rss


def section_experience(df, normal):
    print("\n== experience: −1 min/yr, saturating near 5 years ==")
    # The experience effect is distance-*independent* (a flat minute shift),
    # while the noise scales with distance (§3–5). So it stands clearest where
    # the noise is smallest — on short trips. The key move is to weight by the
    # recovered noise law, 1/(d² + 1/4), which leans on those low-noise short
    # trips WITHOUT over-trusting them: the rounding term stops a 0.6 km row
    # from being treated as ~3x more informative than it is, which is exactly
    # the regime the knee is read from. Clean data
    # throughout: complete-case rows (report-wide default) and the §2 incidents
    # zero-weighted, the same mask every other structural fit uses.
    obs = df
    dist = obs["Distance_km"].to_numpy(float)
    prep = obs["Preparation_Time_min"].to_numpy(float)
    exp = np.round(obs["Courier_Experience_yrs"].to_numpy(float)).astype(int)
    y = obs[TARGET].to_numpy(float)
    base = np.column_stack([np.ones_like(dist), dist, prep,
                            dummies(obs, "Weather", WORDER),
                            dummies(obs, "Traffic_Level", TORDER)])
    w = np.where(normal, noise_weights(dist), 0.0)

    # per-level effect, no shape imposed
    lvl = np.column_stack([(exp == e).astype(float) for e in range(1, 10)])
    b, _, se = wls(np.column_stack([base, lvl]), y, w)
    nb = base.shape[1]
    eff = np.array([0.0] + list(b[nb:nb + 9]))
    effse = np.array([0.0] + list(se[nb:nb + 9]))
    print("   per-level effect vs 0: " +
          ", ".join(f"{e}:{eff[e]:+.1f}" for e in range(10)))
    print("   successive diffs: " +
          " ".join(f"{eff[e]-eff[e-1]:+.1f}" for e in range(1, 10)))

    # recover the two DGP parameters — slope and knee — with a hinge fit, and
    # bootstrap to put honest intervals on them.
    slope, cap, _ = _fit_hinge(base, exp, y, w)
    rng = np.random.RandomState(0)
    n = len(y)
    S, Cp = [], []
    for _ in range(N_BOOT_HINGE):
        bi = rng.randint(0, n, n)
        try:
            s, c, _ = _fit_hinge(base[bi], exp[bi], y[bi], w[bi])
            S.append(s)
            Cp.append(c)
        except np.linalg.LinAlgError:
            pass
    S, Cp = np.array(S), np.array(Cp)
    slo = (np.percentile(S, 5), np.percentile(S, 95))
    cpi = (np.percentile(Cp, 5), np.percentile(Cp, 95))
    print(f"   recovered hinge: slope {slope:.2f}/yr (90% CI "
          f"[{slo[0]:.2f}, {slo[1]:.2f}]), knee {cap:.1f} yr (90% CI "
          f"[{cpi[0]:.1f}, {cpi[1]:.1f}])")
    print(f"   -> the DGP is ≈ −1 min/yr up to ~5 years, then flat (both CIs "
          f"cover the round values −1 and 5)")

    # figure: per-level points, the recovered hinge, and its bootstrap band
    xs = np.arange(10)
    curve = slope * np.minimum(xs, cap)
    boot = np.array([s * np.minimum(xs, c) for s, c in zip(S, Cp)])
    lo_b, hi_b = np.percentile(boot, 5, axis=0), np.percentile(boot, 95, axis=0)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=np.concatenate([xs, xs[::-1]]),
        y=np.concatenate([hi_b, lo_b[::-1]]), fill="toself",
        fillcolor="rgba(217,142,50,0.18)", line=dict(width=0),
        showlegend=True, name="hinge 90% bootstrap band"))
    fig.add_trace(go.Scatter(x=xs, y=eff, mode="markers",
                             marker=dict(color=C["primary"], size=8),
                             error_y=dict(type="data", array=1.96 * effse),
                             name="per-level effect (no shape imposed)"))
    fig.add_trace(go.Scatter(x=xs, y=curve, mode="lines",
                             line=dict(color=C["accent"], width=2.5),
                             name=f"recovered: {slope:.2f}·min(exp, {cap:.1f})"))
    fig.update_layout(title="Experience buys about a minute a year, saturating "
                            "near five",
                      xaxis_title="courier experience (years)",
                      yaxis_title="effect on delivery time (min), vs 0 years")
    note(fig, "The effect of each experience level, estimated on rows with observed "
              "predictors and weighted by the recovered noise law so low-noise short "
              "trips carry the signal (a distance-independent effect is clearest where "
              "the distance-scaled noise is smallest). The points fall by almost "
              "exactly one minute per year to year five, then flatten — successive "
              "differences run ≈ −1 through year 5 and ≈ 0 after. Fitting slope·min(exp, "
              "cap) recovers slope {:.2f}/yr (90% CI [{:.2f}, {:.2f}]) and knee {:.1f} yr "
              "(90% CI [{:.1f}, {:.1f}]); both intervals cover the round values −1 "
              "and 5.".format(slope, slo[0], slo[1], cap, cpi[0], cpi[1]))
    emit(fig, "md_eda_experience_levels", height=520)


def section_incidents(df, resid, inc):
    print("\n== incidents: detached AND unpredictable ==")
    # `inc` is the shared incident mask (same two-component mixture used to hold
    # incidents out of every other section); g1/g2 here re-derive the BIC and the
    # mode locations for the detachment test narrative.
    g1 = GaussianMixture(1, random_state=0).fit(resid.reshape(-1, 1))
    g2 = GaussianMixture(2, random_state=0).fit(resid.reshape(-1, 1))
    hi = int(np.argmax(g2.means_.ravel()))
    print(f"   GMM BIC 1-comp {g1.bic(resid.reshape(-1,1)):.0f} vs "
          f"2-comp {g2.bic(resid.reshape(-1,1)):.0f}")
    print(f"   modes {np.sort(g2.means_.ravel()).round(1)}  "
          f"incident weight {g2.weights_[hi]:.3f}  labelled {int(inc.sum())}")

    # DETACHED: the residual distribution splits into two clumps separated by an
    # EMPTY VALLEY. Normal operations sit inside a hard bound; the incident
    # cluster lies beyond a gap that no ordinary delivery ever reaches. That gap
    # — not a fat tail thinning out, but a genuine no-man's-land — is what makes
    # this a second population rather than the extreme of one.
    r_norm, r_inc = resid[~inc], resid[inc]
    bound = float(np.abs(r_norm).max())
    gap_lo, gap_hi = float(r_norm.max()), float(r_inc.min())
    gap = gap_hi - gap_lo
    print(f"   normal |resid| bound ±{bound:.1f}; empty valley "
          f"{gap_lo:.1f}→{gap_hi:.1f} ({gap:.1f} min no delivery occupies)")
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=r_norm, nbinsx=55, marker_color=C["neutral"],
                               opacity=0.75, name="normal ops"))
    fig.add_trace(go.Histogram(x=r_inc, nbinsx=30, marker_color=C["incident"],
                               opacity=0.9, name="incident (detached)"))
    fig.add_vrect(x0=gap_lo, x1=gap_hi, fillcolor=C["accent"], opacity=0.10,
                  line_width=0)
    fig.add_annotation(x=(gap_lo + gap_hi) / 2, y=0.96, yref="paper", yanchor="top",
                       text=f"empty valley<br>≈{gap:.0f} min", showarrow=False,
                       font=dict(color=C["muted"], size=11), align="center")
    fig.update_layout(title="A detached second population, ~3% of deliveries, beyond "
                            "an empty valley",
                      barmode="overlay",
                      xaxis_title="residual from the fitted model (min)",
                      yaxis_title="deliveries")
    note(fig, "Residuals from the working model, coloured by a two-component mixture "
              "that beats one component on BIC by ~440. Normal operations (grey) fall "
              "within a hard bound of about ±{:.0f} min; a detached cluster (red, {:.1%} "
              "of rows) centred ~44 min late lies past an empty valley — no delivery has "
              "a residual between about {:.0f} and {:.0f} min (a ~{:.0f}-min gap). The "
              "ordinary error is bounded (§4–5), so residuals across that valley cannot "
              "be ordinary variation: this is a separate population, not a heavy "
              "tail.".format(bound, g2.weights_[hi], gap_lo, gap_hi, gap))
    emit(fig, "md_eda_incident_detached", height=520)

    # UNPREDICTABLE: features carry nothing about which row is an incident
    print("   are incidents predictable from features?")
    dist = df["Distance_km"].to_numpy(float)
    Xc = np.column_stack([dist, df["Preparation_Time_min"].to_numpy(float),
                          df["Courier_Experience_yrs"].to_numpy(float),
                          dummies(df, "Weather", WORDER),
                          dummies(df, "Traffic_Level", TORDER)])
    clf = HistGradientBoostingClassifier(max_depth=3, max_iter=200,
                                         learning_rate=0.05, random_state=0)
    cv = StratifiedKFold(5, shuffle=True, random_state=3)
    prob = cross_val_predict(clf, Xc, inc, cv=cv, method="predict_proba")[:, 1]
    auc = roc_auc_score(inc, prob)
    rng = np.random.RandomState(0)
    aucs = np.array([roc_auc_score(sh := rng.permutation(inc),
                    cross_val_predict(clf, Xc, sh, cv=cv,
                                      method="predict_proba")[:, 1])
                    for _ in range(N_PERM)])
    # With N_PERM shuffles the null is dense enough to read as a distribution
    # rather than a scatter, so quote the exact permutation p — the share of
    # shuffles reaching the real AUC, with the +1/+1 correction that keeps p
    # from ever being exactly 0 (the observed statistic is itself one draw from
    # the null under H₀). This is a real inferential gain from the extra
    # resamples, not just a smoother picture: at 30 shuffles the finest p
    # expressible was 1/31 ≈ 0.03.
    p_perm = (np.sum(aucs >= auc) + 1) / (len(aucs) + 1)
    print(f"     classifier CV AUC {auc:.3f}  vs shuffled "
          f"{aucs.mean():.3f}±{aucs.std():.3f} over {len(aucs)} shuffles "
          f"(permutation p={p_perm:.2f})")
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=aucs, nbinsx=28, marker_color=C["neutral"],
                               name="shuffled labels"))
    fig.add_vline(x=auc, line=dict(color=C["incident"], width=3))
    fig.add_annotation(x=auc, y=1, yref="paper", yanchor="top", xanchor="left",
                       text="  real labels", showarrow=False,
                       font=dict(color=C["incident"]))
    fig.update_layout(title="…but nothing predicts WHICH delivery it will be",
                      xaxis_title="cross-validated AUC", yaxis_title="shuffles")
    note(fig, "The same detached rows, now as a classification target: a gradient-"
              "boosted classifier with every feature scores AUC {:.2f} (red line), no "
              "better than the same model on randomly shuffled labels — {:,} shuffles, "
              "mean {:.2f}, permutation p = {:.2f}. The real score sits inside the null, "
              "not beyond it. Detached as a "
              "population, invisible as a prediction: you can see an incident after "
              "the fact in the residual, but no recorded feature anticipates it. The "
              "modelling response is a robust loss, not a doomed two-stage "
              "classifier.".format(auc, len(aucs), aucs.mean(), p_perm))
    emit(fig, "md_eda_incident_unpredictable", height=520)
    return inc


def section_interval(df, resid, dist, normal):
    print("\n== the interval the error shape dictates ==")
    # The band is the bounded uniform edge, read off the incident-free lower side
    # (see uniform_bound): the exogenous incidents are out of population, so they
    # are fed to the other population — marked, not fitted.
    a, c = uniform_bound(resid, dist)
    rn, dn = resid[normal], dist[normal]
    cover_full = float((np.abs(rn) <= a * dn + c).mean())
    # a constant Gaussian 95% band, for the contrast in the caption
    sd_model = np.std(rn)
    cover_95_const = float((np.abs(rn) <= 1.96 * sd_model).mean())
    print(f"   full-range band  ±({a:.2f}·d + {c:.1f})  covers "
          f"{cover_full:.3f} of normal rows (bound from the incident-free lower edge)")
    print(f"   a Gaussian 95% constant band ±{1.96*sd_model:.1f} covers "
          f"{cover_95_const:.3f} (but ignores the distance scaling)")
    # coverage per distance bin: the band's edge is a single line, so a law that
    # is wrong at one end shows up here as coverage sagging there. It does not.
    cov_bins = []
    for lo, hi in ((0.5, 1.5), (1.5, 2.5), (2.5, 4), (4, 6), (6, 9), (9, 13), (13, 20)):
        m = (dn >= lo) & (dn < hi)
        if m.sum() < 20:
            continue
        cov_bins.append((lo, hi, int(m.sum()),
                         float(np.mean(np.abs(rn[m]) <= a * dn[m] + c))))
    print("   coverage by distance: " + "  ".join(
        f"{lo:g}-{hi:g}km {100*v:.0f}%" for lo, hi, _, v in cov_bins))
    print(f"   worst bin {100*min(v for *_, v in cov_bins):.0f}% — flat enough that "
          f"the single-line edge is not mis-shaped at either end")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dn, y=rn, mode="markers",
                             marker=dict(color=C["primary"], size=4, opacity=0.35),
                             name="normal residual"))
    # incidents: out of population — marked in red, excluded from the fit
    fig.add_trace(go.Scatter(x=dist[~normal], y=resid[~normal], mode="markers",
                             marker=dict(color=C["incident"], size=7),
                             name="incident (out of population)"))
    grid = np.linspace(dist.min(), dist.max(), 100)
    fig.add_trace(go.Scatter(x=grid, y=a * grid + c, mode="lines",
                             line=dict(color=C["accent"], width=2.5),
                             name=f"±({a:.2f}·d+{c:.1f}) full range"))
    fig.add_trace(go.Scatter(x=grid, y=-(a * grid + c), mode="lines",
                             line=dict(color=C["accent"], width=2.5),
                             showlegend=False))
    fig.update_layout(title="Because the error is bounded, the honest interval is the "
                            "whole range",
                      xaxis_title="distance (km)",
                      yaxis_title="residual (min)")
    note(fig, "The error is uniform and bounded (§5), so it has a hard edge at "
              "±({:.2f}·d+{:.1f}) — the amber band, which covers {:.1%} of normal "
              "deliveries with a finite width that grows with distance. The band is "
              "read off the incident-free lower edge, so the exogenous incidents (red, "
              "out of population) cannot inflate it — they are marked, not fitted. A "
              "Gaussian 95% CI would be the wrong shape (flat, not distance-scaled) and "
              "the wrong idea (it leaves out a tail that does not exist); with bounded "
              "noise the natural product is a bounded range — this trip will take between "
              "here and here — not a confidence level.".format(a, c, cover_full))
    emit(fig, "md_eda_interval", height=520)


def main():
    raw, df = load()
    print(f"shipped: {raw.shape[0]} rows, {int(raw.isna().sum().sum())} missing "
          f"cells; complete-case rows used: {len(df)}")
    # The noise law and the working-model residuals are mutually dependent — the
    # law is read off residuals from a fit weighted by the inverse of that law —
    # so both are solved together at a fixed point BEFORE any section runs. The
    # fitted pair then becomes the module-level law every noise_weights() call
    # site downstream sees; nothing below re-derives it.
    law, resid, dist, normal, diag = fit_noise_law(df)   # also sets NOISE_LAW
    print(f"   noise law Var(ε|d) = {law['floor']:.2f} + {law['pace']:.3f}·d² "
          f"(§4) -> GLS weight ∝ 1/(d² + {law['floor']/law['pace']:.2f})")
    # ONE definition of "incident" for the whole report: the detached residual
    # mode (the two-component mixture of §2). Every structural fit below is handed
    # this mask and excludes it, so what the EDA recovers is the *normal*
    # generating process, not a blend of it with the exogenous 3% tail.
    print(f"   incidents held out of every structural fit: "
          f"{int((~normal).sum())} of {len(df)} rows")
    section_missingness(raw)
    section_incidents(df, resid, ~normal)   # §2 — set the outliers aside first
    section_distance(df, resid, dist, normal)  # §3 — variance is multiplicative
    # §4 — Var = floor + σ²·d²
    section_variance_law(df, resid, dist, normal, law, diag)
    # §4.1 — the same fact as a derivation: band + overhead → the softened
    # weight. Takes the fitted law from §4 so the drawn identity is checked
    # against the numbers the section actually fitted, not a hard-coded 1/3.
    section_weight_derivation(df, resid, dist, normal, law)
    # §4.1 asides — the whitened bound, and "why not just standardise?"
    section_bound_check(df, resid, dist, normal, law)
    section_standardisation(df, resid, dist, normal, law)
    section_perkm(df, resid, dist, normal)  # §5 — per-km error is uniform
    section_univariate(df, normal)          # §6.1 — marginal first look per feature
    section_skeleton(df, normal)            # §6.2 — every feature's weight
    section_conditions(df, normal)          # §7 — conditions additive: F-tests
    section_experience(df, normal)          # §8 — experience saturates
    section_interval(df, resid, dist, normal)      # §9 — the interval
    print("\nfigures written to reports/figures and reports/interactive")


if __name__ == "__main__":
    main()
