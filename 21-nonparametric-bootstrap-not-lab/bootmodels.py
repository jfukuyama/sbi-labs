"""True distributions and fitted models for the lecture-21 bootstrap app.

A distribution is anything with
    sample(rng, n) -> array of n draws
    pdf(grid)      -> density on a grid (used only for drawing)
    name           -> a short label

TRUTHS holds the built-in true distributions; you can pass your own Truth to
app.Observed. FAMILIES holds the parametric families the parametric bootstrap
can fit. fit(family, x, df) returns a fitted distribution, or raises
ValueError with a message the app shows.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from scipy import stats


@dataclass
class Truth:
    name: str
    sample: Callable          # sample(rng, n)
    pdf: Callable             # pdf(grid)
    xlim: tuple = None        # plotting range; None = from the data


def _smoothed_data(values, bw, name):
    """Kernel density estimate as a distribution: pick a value, add N(0, bw^2)."""
    values = np.asarray(values, float)
    return Truth(
        name=name,
        sample=lambda rng, n: rng.choice(values, n) + rng.normal(0, bw, n),
        pdf=lambda g: stats.norm.pdf(np.asarray(g)[:, None], values[None, :], bw).mean(axis=1),
        xlim=(values.min() - 4 * bw, values.max() + 4 * bw))


GFR = np.loadtxt(Path(__file__).with_name("gfr.txt"))

TRUTHS = {
    "Normal(9, 3²)": Truth(
        "Normal(9, 3²)",
        lambda rng, n: rng.normal(9, 3, n),
        lambda g: stats.norm.pdf(g, 9, 3), (-3, 21)),
    "Gamma(2, scale 3): skewed": Truth(
        "Gamma(2, scale 3)",
        lambda rng, n: rng.gamma(2, 3, n),
        lambda g: stats.gamma.pdf(g, 2, scale=3), (0, 30)),
    "Two bumps": Truth(
        "0.7·N(0, 1) + 0.3·N(4, 0.7²)",
        lambda rng, n: np.where(rng.random(n) < 0.7, rng.normal(0, 1, n), rng.normal(4, 0.7, n)),
        lambda g: 0.7 * stats.norm.pdf(g, 0, 1) + 0.3 * stats.norm.pdf(g, 4, 0.7), (-4, 7)),
    "Smoothed gfr (CASI 10.4)": _smoothed_data(GFR, 4.0, "smoothed gfr"),
}


# ---------------------------------------------------------------------- fitted models
@dataclass
class Fitted:
    name: str
    sample: Callable
    pdf: Callable


def fit_normal(x, df=None):
    m, s = x.mean(), x.std()          # MLE (divide by n)
    if s == 0:
        raise ValueError("all observations are equal; can't fit a normal")
    return Fitted(f"Normal(μ̂ = {m:.3g}, σ̂ = {s:.3g})",
                  lambda rng, n: rng.normal(m, s, n),
                  lambda g: stats.norm.pdf(g, m, s))


def fit_gamma(x, df=None):
    if np.any(x <= 0):
        raise ValueError("the gamma family needs positive data")
    a, _, sc = stats.gamma.fit(x, floc=0)
    return Fitted(f"Gamma(shape {a:.3g}, scale {sc:.3g})",
                  lambda rng, n: rng.gamma(a, sc, n),
                  lambda g: stats.gamma.pdf(g, a, scale=sc))


def _poisson_irls(X, y, ridge=1e-4, iters=100):
    """Poisson regression with log link, by Newton's method, with a small ridge
    penalty so that fits with empty bins still converge."""
    beta = np.zeros(X.shape[1])
    beta[0] = np.log(max(y.mean(), 1e-8))
    P = ridge * np.eye(X.shape[1])
    P[0, 0] = 0
    for _ in range(iters):
        mu = np.exp(np.clip(X @ beta, -50, 50))
        step = np.linalg.solve(X.T @ (mu[:, None] * X) + P, X.T @ (y - mu) - P @ beta)
        beta += step
        if np.max(np.abs(step)) < 1e-8:
            break
    return np.exp(np.clip(X @ beta, -50, 50))


def fit_logpoly(x, df=4, nbins=40):
    """Lindsey's method (CASI 10.4): bin the data and model the bin counts as
    Poisson with log(mean) a polynomial of degree df in the bin center. The fit is
    a histogram-shaped density on [min - 25% range, max + 25% range]; draws pick
    a bin, then a uniform point inside it."""
    lo, hi = x.min(), x.max()
    pad = 0.25 * (hi - lo) if hi > lo else 1.0
    edges = np.linspace(lo - pad, hi + pad, nbins + 1)
    w = edges[1] - edges[0]
    centers = edges[:-1] + w / 2
    y = np.histogram(x, edges)[0].astype(float)
    u = (centers - centers.mean()) / (centers.max() - centers.mean())   # in [-1, 1]
    X = np.polynomial.legendre.legvander(u, df)
    mu = _poisson_irls(X, y)
    p = mu / mu.sum()

    def sample(rng, n):
        k = rng.choice(nbins, n, p=p)
        return edges[k] + w * rng.random(n)

    def pdf(g):
        g = np.asarray(g)
        k = np.floor((g - edges[0]) / w).astype(int)
        inside = (k >= 0) & (k < nbins)
        return np.where(inside, p[np.clip(k, 0, nbins - 1)] / w, 0.0)

    return Fitted(f"log-polynomial, degree {df}", sample, pdf)


FAMILIES = {"normal": fit_normal, "gamma": fit_gamma, "log-polynomial (Lindsey)": fit_logpoly}


def fit(family, x, df=4):
    return FAMILIES[family](np.asarray(x, float), df)
