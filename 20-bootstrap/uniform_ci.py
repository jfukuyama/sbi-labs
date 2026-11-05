"""The Uniform[0, theta] model, the max estimator, and the confidence intervals
from lecture 19.

    X_1, ..., X_n  iid  Uniform[0, theta],      theta_hat = max(X_1, ..., X_n)

Edit freely, then restart the kernel so ci_app.py picks up your changes.
"""

import numpy as np

LECTURE_DATA = np.array([1.6, 5.2, 1.7, 8.3, 0.7])   # the lecture-19 example (true theta = 10)
LEVEL = 0.95
B_INNER = 50          # inner bootstrap size for the bootstrap-t standard error


def simulate(rng, theta, n, B=None):
    """Datasets of n draws, iid Uniform[0, theta].

    theta may be a number or an array of generating values. The result has shape
    theta.shape + (B,) + (n,): B datasets for each theta (omit B for one dataset).
    """
    theta = np.asarray(theta, float)
    shape = theta.shape + (() if B is None else (B,)) + (n,)
    high = theta.reshape(theta.shape + (1,) * (len(shape) - theta.ndim))
    return rng.uniform(0, high, size=shape)


def estimate(X):
    """theta_hat = max(X_1, ..., X_n), dataset by dataset (the last axis)."""
    return X.max(axis=-1)


def se_hat(theta_hat, n, rng, B_inner=B_INNER):
    """Estimated SD of theta_hat, by a small parametric bootstrap: simulate B_inner
    datasets from Uniform[0, theta_hat] and take the SD of their maxima.
    (Only theta_hat is needed, because that is all the fitted model uses.)"""
    return estimate(simulate(rng, theta_hat, n, B_inner)).std(axis=-1, ddof=1)


# ---------------------------------------------------------------- relationships
# r(theta_hat, t): how an estimate relates to a candidate value t of the target.

def relationship(kind, theta_hat, t, se=None):
    if kind == "difference":
        return theta_hat - t
    if kind == "ratio":
        return theta_hat / t
    if kind == "t":
        return (theta_hat - t) / se
    raise ValueError(kind)


def invert(kind, theta_hat, a, b, se=None):
    """The set {t : a <= r(theta_hat, t) <= b}, returned as (lower, upper)."""
    if kind == "difference":
        return theta_hat - b, theta_hat - a
    if kind == "ratio":                       # a > 0 here, since theta_hat > 0
        return theta_hat / b, theta_hat / a
    if kind == "t":
        return theta_hat - b * se, theta_hat - a * se
    raise ValueError(kind)


def relationship_draws(kind, theta_sim, n, B, rng):
    """Simulate B datasets from Uniform[0, theta_sim] and record
    R = r(theta_hat(X), theta_sim) for each. Also returns the estimates."""
    th = estimate(simulate(rng, theta_sim, n, B))
    se = se_hat(th, n, rng) if kind == "t" else None
    return relationship(kind, th, theta_sim, se), th


def band(R, level=LEVEL):
    """The middle `level` of the simulated relationship values: (a, b)."""
    return tuple(np.quantile(R, [(1 - level) / 2, (1 + level) / 2], axis=-1))


# ---------------------------------------------------------------- the procedures

METHODS = {
    "oracle_diff":  dict(label="Oracle: difference",       rel="difference", at="truth"),
    "oracle_ratio": dict(label="Oracle: ratio",            rel="ratio",      at="truth"),
    "percentile":   dict(label="Naive percentile",         rel=None,         at="fit"),
    "diff":         dict(label="Bootstrap: difference",    rel="difference", at="fit"),
    "ratio":        dict(label="Bootstrap: ratio (pivot)", rel="ratio",      at="fit"),
    "boot_t":       dict(label="Bootstrap t",              rel="t",          at="fit"),
}


def intervals(X, theta0, rng, B=1000, level=LEVEL):
    """Every interval in METHODS for each dataset in X (shape (K, n) or (n,)).
    Returns {method: (lower, upper)} with arrays of length K."""
    X = np.atleast_2d(X)
    K, n = X.shape
    th = estimate(X)                                       # (K,)
    out = {}

    # Oracle: simulate at the true theta0 (impossible in practice).
    # One set of B datasets serves every observed dataset.
    th0 = estimate(simulate(rng, theta0, n, B))
    for kind, key in [("difference", "oracle_diff"), ("ratio", "oracle_ratio")]:
        a, b = band(relationship(kind, th0, theta0), level)
        out[key] = invert(kind, th, a, b)

    # Bootstrap: for each observed dataset, B datasets from Uniform[0, theta_hat(x)].
    ths = estimate(simulate(rng, th, n, B))                # (K, B)
    out["percentile"] = band(ths, level)                   # percentiles of theta_hat*
    for kind, key in [("difference", "diff"), ("ratio", "ratio")]:
        a, b = band(relationship(kind, ths, th[:, None]), level)
        out[key] = invert(kind, th, a, b)

    # Bootstrap t: an estimated SE for the observed data and for every bootstrap dataset.
    se_obs = se_hat(th, n, rng)
    se_star = np.empty_like(ths)
    chunk = max(1, int(4e6 // (B * B_INNER * n)))         # keep memory modest
    for i in range(0, K, chunk):
        se_star[i:i + chunk] = se_hat(ths[i:i + chunk], n, rng)
    a, b = band(relationship("t", ths, th[:, None], se_star), level)
    out["boot_t"] = invert("t", th, a, b, se_obs)
    return out
