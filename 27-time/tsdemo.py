"""Reusable functions for the Lecture 27 notebook ("A tiny bit of time series").

Model (univariate):
    Y_t = a + b s_t + U_t,
    U_1 ~ N(0, sigma^2),   U_t = rho U_{t-1} + sigma sqrt(1 - rho^2) Z_t,
    Z_t iid N(0, 1),  |rho| < 1.
sigma is the *marginal* residual SD, so changing rho leaves Var(U_t) fixed.
rho = 0 is exactly the trend + iid N(0, sigma^2) model.

Model (bivariate, no trend):
    X_t = rho X_{t-1} + sqrt(1-rho^2) eps_t,   Y_t = rho Y_{t-1} + sqrt(1-rho^2) eta_t,
    (eps_t, eta_t) iid N2(0, [[1, c], [c, 1]]),  (X_1, Y_1) ~ N2(0, [[1, c], [c, 1]]).
With the shared rho, c is also the contemporaneous correlation cor(X_t, Y_t).
"""

import pathlib

import numpy as np
import pandas as pd
from scipy import optimize
from scipy.signal import lfilter

# ----------------------------------------------------------------------------
# Real data: load the cache written by fetch_data.py, make an aligned weekly
# series.  No forward filling.
# ----------------------------------------------------------------------------

def load_weekly_prices(data_dir):
    """Return (weekly DataFrame, report dict) or (None, reason) if no cache.

    Weekly convention: weeks end on Friday (pandas 'W-FRI').  Each series'
    weekly value is its LAST available daily observation in that week
    (for gold, usually the Friday close; for Bitcoin, the Friday value since
    it trades every day).  A week with no gold observation is MISSING: it is
    dropped from the aligned table and counted, never filled.
    """
    data_dir = pathlib.Path(data_dir)
    fg = data_dir / "gold_daily_usd_per_oz.csv"
    fb = data_dir / "bitcoin_daily_usd.csv"
    if not (fg.exists() and fb.exists()):
        return None, "cached files not found; run fetch_data.py with internet access"
    g = pd.read_csv(fg, parse_dates=["date"]).set_index("date")["gold_usd_per_oz"]
    b = pd.read_csv(fb, parse_dates=["date"]).set_index("date")["btc_usd"]
    gw, gn = g.resample("W-FRI").last(), g.resample("W-FRI").count()
    bw, bn = b.resample("W-FRI").last(), b.resample("W-FRI").count()
    wk = pd.concat({"gold": gw, "btc": bw, "gold_days": gn, "btc_days": bn}, axis=1)
    # keep only complete Saturday-to-Friday weeks inside the download window
    first_day = min(g.index.min(), b.index.min()).normalize()
    last_day = max(g.index.max(), b.index.max()).normalize()
    partial = wk[(wk.index - pd.Timedelta(days=6) < first_day) | (wk.index > last_day)]
    wk = wk.drop(partial.index)
    weeks_total = len(wk)
    missing = wk[(wk.gold_days == 0) | (wk.btc_days == 0)]
    wk = wk[(wk.gold_days > 0) & (wk.btc_days > 0)].copy()
    report = dict(partial_weeks_at_ends_dropped=[d.date().isoformat() for d in partial.index],
                  complete_weeks_in_window=weeks_total, weeks_dropped_missing=len(missing),
                  dropped_weeks=[d.date().isoformat() for d in missing.index],
                  weeks_used=len(wk),
                  gold_days_per_week=wk.gold_days.value_counts().sort_index().to_dict(),
                  first_week_end=wk.index[0].date().isoformat(),
                  last_week_end=wk.index[-1].date().isoformat())
    return wk, report


# ----------------------------------------------------------------------------
# Simulators
# ----------------------------------------------------------------------------

def ar1_from_z(Z, rho, sigma):
    """Turn standard normals Z (shape (..., n)) into stationary AR(1) paths.

    U_1 = sigma Z_1 (the stationary distribution), then
    U_t = rho U_{t-1} + sigma sqrt(1-rho^2) Z_t.
    Deterministic given Z, which is what gives us common random numbers.
    """
    Z = np.asarray(Z, dtype=float)
    x = sigma * np.sqrt(1.0 - rho ** 2) * Z
    x[..., 0] = sigma * Z[..., 0]
    return lfilter([1.0], [1.0, -rho], x, axis=-1)


def sim_trend_ar1(theta, s, rng=None, size=None, Z=None):
    """Simulate records Y = a + b x + U at a fixed regressor x (passed as s),
    e.g. the time index t = 1..n or log Bitcoin.  theta = (a, b, sigma, rho)."""
    a, b, sigma, rho = theta
    if Z is None:
        shape = (len(s),) if size is None else (size, len(s))
        Z = rng.standard_normal(shape)
    return a + b * s + ar1_from_z(Z, rho, sigma)


def sim_bivariate(n, rho, c, rng, size):
    """`size` independent bivariate records, each array of shape (size, n)."""
    E = rng.standard_normal((2, size, n))
    eps = E[0]
    eta = c * E[0] + np.sqrt(1.0 - c ** 2) * E[1]   # cor(eps_t, eta_t) = c
    # unit marginal variance: U_1 = Z_1, innovations scaled by sqrt(1-rho^2)
    return ar1_from_z(eps, rho, 1.0), ar1_from_z(eta, rho, 1.0)


# ----------------------------------------------------------------------------
# Summaries:  the SAME regression + residual procedure for observed and
# simulated records.
# ----------------------------------------------------------------------------

SUMMARY_NAMES = ["OLS intercept", "OLS slope", "log MSE of OLS fit", "lag-1 resid corr"]


class Summaries:
    """S(y) = (OLS a, OLS b, log mean squared residual, lag-1 residual corr).

    Works on one record (n,) or a stack of records (R, n).
    """

    def __init__(self, s):
        self.s = np.asarray(s, float)
        X = np.column_stack([np.ones_like(self.s), self.s])
        self.X = X
        self.H = np.linalg.solve(X.T @ X, X.T)      # (2, n): coef = H y

    def __call__(self, Y):
        Y = np.atleast_2d(Y)
        coef = Y @ self.H.T                          # (R, 2)
        e = Y - coef @ self.X.T                      # fitted residuals
        ms = np.mean(e ** 2, axis=1)
        r1 = np.sum(e[:, 1:] * e[:, :-1], axis=1) / np.sum(e ** 2, axis=1)
        return np.column_stack([coef, np.log(ms), r1])

    def residuals(self, y):
        coef = self.H @ y
        return y - self.X @ coef


def lag1_corr(x):
    """The single lag-correlation summary used in the lecture."""
    x = np.asarray(x) - np.mean(x)
    return np.sum(x[1:] * x[:-1]) / np.sum(x ** 2)


# ----------------------------------------------------------------------------
# SMM
# ----------------------------------------------------------------------------

class SMM:
    """Simulated method of moments for theta = (a, b, sigma, rho).

    L(theta) = sum_j ( [S_j(y) - Sbar_j(theta)] / d_j )^2,
    Sbar(theta) = average of S over R simulated records built from a FIXED
    block of standard normals Z (common random numbers), so L is a smooth,
    deterministic function of theta.  d_j are fixed pilot scales.

    model='ar1' fits (a, b, sigma, rho); model='iid' fixes rho = 0 and fits
    (a, b, sigma), with the same summaries and scales.

    `s` is any fixed regressor: the time index t = 1..n, or a covariate x
    (e.g. log Bitcoin), giving Y = a + b x + U with the same AR(1) errors,
    simulated conditional on the observed x.

    For numerical conditioning only, fit() optimises over
    (a + b mean(x), b sd(x), sigma, rho), i.e. the level at the mean of x and
    the slope per SD of x.  This is a one-to-one reparameterisation of the
    same model and the same loss; estimates are returned as (a, b, sigma, rho)
    in the units of x.

    The estimator is fully determined by (s, R, seed, d, bounds, starts), so
    reusing the same object in the bootstrap means reusing the same
    estimator.
    """

    RHO_BOUNDS = (-0.99, 0.995)

    def __init__(self, s, R=200, seed=2027, d=None):
        self.s = np.asarray(s, float)
        self.n = len(self.s)
        self.R = R
        self.Z = np.random.default_rng(seed).standard_normal((R, self.n))
        self.summ = Summaries(self.s)
        self.d = None if d is None else np.asarray(d, float)
        self._c, self._h = self.s.mean(), self.s.std()

    def _to_phi(self, th):
        th = np.asarray(th, float)
        return np.array([th[0] + th[1] * self._c, th[1] * self._h, th[2], th[3]])

    def _to_theta(self, ph):
        b = ph[1] / self._h
        return np.array([ph[0] - b * self._c, b, ph[2], ph[3]])

    # -- pieces ---------------------------------------------------------------
    def crude(self, y):
        """Naive plug-in start: OLS line, residual SD, lag-1 residual corr."""
        S = self.summ(y)[0]
        return np.array([S[0], S[1], np.exp(S[2] / 2), np.clip(S[3], -0.9, 0.95)])

    def set_pilot_scales(self, theta_pilot, R=2000, seed=1):
        """d_j = SD of S_j across single simulated records at a pilot theta."""
        rng = np.random.default_rng(seed)
        S = self.summ(sim_trend_ar1(theta_pilot, self.s, rng, size=R))
        self.d = S.std(axis=0, ddof=1)
        return self.d

    def sbar(self, theta):
        return self.summ(sim_trend_ar1(theta, self.s, Z=self.Z)).mean(axis=0)

    def loss(self, theta, S_obs):
        return float(np.sum(((S_obs - self.sbar(theta)) / self.d) ** 2))

    def bounds(self, y):
        """Optimiser bounds on (level at mean x, slope per SD of x, sigma, rho),
        built from the observed record."""
        S = self.summ(y)[0]
        ph = self._to_phi(S[:2].tolist() + [0, 0])
        sd = np.exp(S[2] / 2)
        span = 10 * sd
        return [(ph[0] - span, ph[0] + span), (ph[1] - span, ph[1] + span),
                (0.05 * sd, 20 * sd), self.RHO_BOUNDS]

    # -- fit -----------------------------------------------------------------
    def fit(self, y, model="ar1", starts=None, n_random_starts=3, seed=0,
            return_all=False):
        if self.d is None:
            raise ValueError("set pilot scales d first")
        S_obs = self.summ(y)[0]
        if not np.all(np.isfinite(S_obs)):
            return dict(ok=False, reason="non-finite observed summaries")
        bnds = self.bounds(y)
        free = [0, 1, 2, 3] if model == "ar1" else [0, 1, 2]
        b_free = [bnds[i] for i in free]
        c0 = self.crude(y)
        if model == "iid":
            c0[3] = 0.0
        st = [c0] if starts is None else [np.asarray(x, float) for x in starts]
        rng = np.random.default_rng(seed)
        for _ in range(n_random_starts):
            x = c0.copy()
            x[2] = c0[2] * np.exp(rng.uniform(-0.5, 0.5))
            if model == "ar1":
                x[3] = rng.uniform(-0.5, 0.97)
            st.append(x)

        def full(z):                                   # optimiser coords -> theta
            ph = np.zeros(4)
            ph[free] = z
            return self._to_theta(ph)

        runs = []
        for x0 in st:
            z0 = np.clip(self._to_phi(x0)[free], [lo for lo, _ in b_free], [hi for _, hi in b_free])
            try:
                r = optimize.minimize(lambda z: self.loss(full(z), S_obs), z0,
                                      method="L-BFGS-B", bounds=b_free)
                runs.append((r.fun, full(r.x), r.success))
            except Exception as exc:                       # record, don't hide
                runs.append((np.inf, full(z0), False))
        runs.sort(key=lambda t: t[0])
        L, th, ok = runs[0]
        ph = self._to_phi(th)
        at_bound = [SUMMARY_PARAM[i] for i, (lo, hi) in zip(free, b_free)
                    if min(ph[i] - lo, hi - ph[i]) < 1e-3 * (hi - lo)]
        out = dict(theta=th, loss=L, ok=bool(ok and np.isfinite(L)),
                   at_bound=at_bound, model=model,
                   start_losses=[r[0] for r in runs],
                   S_obs=S_obs, S_fit=self.sbar(th))
        if return_all:
            out["runs"] = runs
        return out

    # -- fast exact solver for the just-identified case ------------------------
    def make_profile_solver(self, grid=None):
        """Fast solver exploiting the structure of these 4 summaries.

        With CRN, Sbar(a,b,sigma,rho) = (a + sigma mA(rho), b + sigma mB(rho),
        2 log sigma + mL(rho), mR(rho)), where m*(rho) are CRN averages of the
        summaries of the unit-scale noise.  Four summaries, four parameters:
        the minimiser sets every term to zero if S_4 is in the range of mR,
        so rho solves mR(rho) = S_4 (1-D), then sigma, a, b follow.
        Used only to make the optional full-run coverage study affordable;
        the notebook checks it agrees with the general optimiser.
        """
        if grid is None:
            grid = np.concatenate([np.linspace(-0.99, 0.9, 190),
                                   np.linspace(0.9005, 0.995, 190)])
        m = np.array([self.summ(ar1_from_z(self.Z, r, 1.0)).mean(axis=0) for r in grid])
        self._grid, self._m = grid, m
        return self

    def fit_fast(self, Y, model="ar1"):
        """Vectorised over records Y (B, n).  Returns theta (B, 4), at_bound (B,)."""
        S = self.summ(Y)
        grid, m = self._grid, self._m
        if model == "ar1":
            mR = m[:, 3]
            if not np.all(np.diff(mR) > 0):
                raise RuntimeError("mR(rho) not monotone on grid; use fit()")
            rho = np.interp(S[:, 3], mR, grid)
            at_bound = (S[:, 3] <= mR[0]) | (S[:, 3] >= mR[-1])
        else:
            rho = np.zeros(len(S))
            at_bound = np.zeros(len(S), bool)
        mA, mB, mL = (np.interp(rho, grid, m[:, j]) for j in range(3))
        sigma = np.exp((S[:, 2] - mL) / 2)
        a = S[:, 0] - sigma * mA
        b = S[:, 1] - sigma * mB
        return np.column_stack([a, b, sigma, rho]), at_bound


SUMMARY_PARAM = ["a", "b", "sigma", "rho"]


def parametric_bootstrap(smm, theta_hat, model, B, seed, fast=False):
    """Simulate B full records at the original times from theta_hat, refit
    each with the SAME estimator.  Returns (thetas (B,4), info DataFrame)."""
    rng = np.random.default_rng(seed)
    th0 = np.array(theta_hat, float)
    if model == "iid":
        th0[3] = 0.0
    Y = sim_trend_ar1(th0, smm.s, rng, size=B)
    if fast:
        th, bound = smm.fit_fast(Y, model)
        info = pd.DataFrame(dict(ok=np.isfinite(th).all(axis=1), at_bound=bound))
        return th, info
    thetas, rows = np.full((B, 4), np.nan), []
    for i in range(B):
        f = smm.fit(Y[i], model=model, starts=[th0], n_random_starts=0, seed=i)
        if model == "ar1" and f.get("loss", np.inf) > 1e-6 and "rho" not in f.get("at_bound", []):
            # just-identified model should reach ~0 unless rho sits at its bound:
            # retry with more starts
            f = smm.fit(Y[i], model=model, starts=[th0], n_random_starts=3, seed=i)
        if f.get("ok", False) or "theta" in f:
            thetas[i] = f["theta"]
        rows.append(dict(ok=f.get("ok", False), at_bound=",".join(f.get("at_bound", []))))
    return thetas, pd.DataFrame(rows)


def basic_interval(est, boot, level=0.95):
    """Basic bootstrap interval: [2 est - q_hi, 2 est - q_lo]."""
    lo, hi = np.nanquantile(boot, [(1 - level) / 2, (1 + level) / 2])
    return 2 * est - hi, 2 * est - lo


# ----------------------------------------------------------------------------
# Rejection ABC (optional)
# ----------------------------------------------------------------------------

def rejection_abc(S_obs, s, d, prior_bounds, n_draws, accept_frac, seed,
                  model="ar1", chunk=20000, use=(0, 1, 2, 3)):
    """Uniform priors on the box prior_bounds = [(lo,hi)]*4 (rho fixed at 0
    if model='iid').  One simulated record per draw; distance
    sqrt(sum_{j in use} ((S_j - S_obs_j)/d_j)^2).  Keeps the accept_frac closest."""
    rng = np.random.default_rng(seed)
    summ = Summaries(s)
    lo = np.array([b[0] for b in prior_bounds])
    hi = np.array([b[1] for b in prior_bounds])
    TH, D = [], []
    done = 0
    while done < n_draws:
        m = min(chunk, n_draws - done)
        th = lo + (hi - lo) * rng.uniform(size=(m, 4))
        if model == "iid":
            th[:, 3] = 0.0
        Z = rng.standard_normal((m, len(s)))
        x = th[:, 2:3] * np.sqrt(1 - th[:, 3:4] ** 2) * Z
        x[:, 0] = th[:, 2] * Z[:, 0]
        U = np.empty_like(x)
        U[:, 0] = x[:, 0]
        for t in range(1, len(s)):                  # per-row rho
            U[:, t] = th[:, 3] * U[:, t - 1] + x[:, t]
        Y = th[:, 0:1] + th[:, 1:2] * s + U
        S = summ(Y)
        TH.append(th)
        u = list(use)
        D.append(np.sqrt((((S[:, u] - S_obs[u]) / d[u]) ** 2).sum(axis=1)))
        done += m
    TH, D = np.vstack(TH), np.concatenate(D)
    k = int(round(accept_frac * n_draws))
    idx = np.argsort(D)[:k]
    return TH[idx], D[idx[-1]], k


# ----------------------------------------------------------------------------
# Testing  H0: c = 0  with known rho
# ----------------------------------------------------------------------------

def abs_corr(X, Y):
    """T = |cor(X_{1:n}, Y_{1:n})| row-wise."""
    X = X - X.mean(axis=-1, keepdims=True)
    Y = Y - Y.mean(axis=-1, keepdims=True)
    return np.abs((X * Y).sum(-1) / np.sqrt((X ** 2).sum(-1) * (Y ** 2).sum(-1)))


def null_T(n, rho, B, rng):
    """T for B complete independent pairs simulated under H0 (c = 0, known rho)."""
    X, Y = sim_bivariate(n, rho, 0.0, rng, B)
    return abs_corr(X, Y)


def mc_pvalue(T_obs, T_null):
    """p = (1 + #{T_b >= T_obs}) / (B + 1)."""
    T_null = np.asarray(T_null)
    return (1 + np.sum(T_null >= T_obs, axis=-1)) / (T_null.shape[-1] + 1)


def perm_T(x, y, B, rng):
    """Individual-time-point permutation of y (destroys within-series order)."""
    idx = np.argsort(rng.uniform(size=(B, len(y))), axis=1)
    return abs_corr(np.broadcast_to(x, (B, len(x))), y[idx])


def binom_se(p, m):
    return np.sqrt(p * (1 - p) / m)


# ----------------------------------------------------------------------------
# Forecasting
# ----------------------------------------------------------------------------

def forecast_paths(theta, y, s, s_future, rng, n_paths):
    """Future trajectories conditional on the observed endpoint.

    u_n = y_n - a - b x_n under THIS theta; U_{n+k} = rho U_{n+k-1} +
    sigma sqrt(1-rho^2) Z.  The trend a + b x is extrapolated (assumption),
    with x = s (observed) and s_future (future regressor values, e.g. t = n+1..n+H).
    For rho = 0 this is just a + b x + sigma Z: u_n has no influence.
    """
    a, b, sigma, rho = theta
    u = y[-1] - a - b * s[-1]
    h = len(s_future)
    Z = rng.standard_normal((n_paths, h))
    x = sigma * np.sqrt(1 - rho ** 2) * Z
    U = lfilter([1.0], [1.0, -rho], x, axis=1, zi=np.full((n_paths, 1), rho * u))[0]
    return a + b * s_future + U


def forecast_mixture(thetas, y, s, s_future, rng, paths_per_draw=5):
    """Mix forecasts over parameter draws; endpoint residual recomputed per draw."""
    out = [forecast_paths(th, y, s, s_future, rng, paths_per_draw)
           for th in thetas if np.all(np.isfinite(th))]
    return np.vstack(out)
