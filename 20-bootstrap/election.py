"""The election-night model, the forecast rule, the bootstraps, and the intervals.

Edit freely, then restart the kernel so app.py picks up your changes.
"""

import numpy as np
from scipy.stats import norm


def simulate_nights(rng, G, m, tau, sigma, omega):
    """G independent election nights with m races each."""
    S = rng.normal(0, tau, size=G)              # shared swing, one per night
    eta = rng.normal(0, omega, size=G)          # early-signal error, one per night
    eps = rng.normal(0, sigma, size=(G, m))     # local surprise, one per race
    X = S + eta                                 # early signal at 8:00 p.m.
    Y = S[:, None] + eps                        # final margins (A minus B)
    C = (X[:, None] * Y > 0).astype(int)        # market calls every race by sign(X); 1 = correct
    return dict(S=S, eta=eta, X=X, Y=Y, C=C)


def parametric_bootstrap_history(a_hat, G, m, rng):
    """One history from the (wrong) fitted model: every race is an independent
    Bernoulli(a_hat) call, C*_ij iid Bernoulli(a_hat). Returns a G x m 0/1 array."""
    return (rng.random((G, m)) < a_hat).astype(int)


def parametric_bootstrap_estimates(a_hat, G, m, B, rng):
    """B values of a_hat* under the fitted iid Bernoulli model, for each a_hat
    (a number or an array). The sum of G*m independent Bernoulli(a_hat) calls is
    Binomial(G*m, a_hat), so we draw the count directly instead of the whole table."""
    a_hat = np.asarray(a_hat, float)
    return rng.binomial(G * m, a_hat[..., None], size=a_hat.shape + (B,)) / (G * m)


def difference_interval(a_hat, R, level=0.95):
    """Invert the relationship r = a_hat - a: with q_lo, q_hi the outer quantiles of
    the simulated R (last axis), keep every a with q_lo <= a_hat - a <= q_hi."""
    q_lo, q_hi = np.quantile(R, [(1 - level) / 2, (1 + level) / 2], axis=-1)
    return a_hat - q_hi, a_hat - q_lo


def naive_bootstrap(C, rng):
    """Resample G*m race rows from the pooled history, ignoring nights.
    Returns flat indices into C.ravel()."""
    return rng.integers(0, C.size, size=C.size)


def night_bootstrap(C, rng):
    """Resample G whole nights; every race from a chosen night comes along.
    Returns row indices into C."""
    G = C.shape[0]
    return rng.integers(0, G, size=G)


def true_accuracy(tau, sigma, omega):
    """a = E[C_ij], exact for the Gaussian model above (see the instructor note).
    If you change the model, replace this with a large simulation, e.g.
    simulate_nights(np.random.default_rng(0), 10**6, 1, tau, sigma, omega)["C"].mean()."""
    t2, s2, o2 = tau**2, sigma**2, omega**2
    rho = t2 / np.sqrt((t2 + o2) * (t2 + s2))
    return 0.5 + np.arcsin(rho) / np.pi


def variance_terms(tau, sigma, omega, n=400_000, seed=1):
    """Var(q_i) and E[q_i(1 - q_i)], where q_i = Phi(sign(X_i) S_i / sigma)."""
    rng = np.random.default_rng(seed)
    S = rng.normal(0, tau, n)
    X = S + rng.normal(0, omega, n)
    q = norm.cdf(np.sign(X) * S / sigma)
    return q.var(), np.mean(q * (1 - q))
