"""Joint distributions, test statistics and the permutation test for the
lecture-24 independence app.

A joint distribution R for (X, Y) is a Joint with
    sample(rng, n, s) -> (x, y), n iid pairs from R_s
    s                 -> the dependence strength; s = 0 means X and Y are independent

Under H0 we can also simulate *unconditionally*, if we know R: draw two
independent datasets from R_s and keep x from the first and y from the second.
That gives X ~ P, Y ~ Q independently, with the same marginals as R_s
(sample_null below). In practice we don't know R, which is why we permute.

The permutation test holds x fixed and permutes y (equivalent to permuting both).
"""

from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

import numpy as np
from scipy import stats


@dataclass
class Joint:
    name: str
    sample: Callable              # sample(rng, n, s) -> (x, y)
    strength_label: str           # what s means, for the slider
    s_max: float = 1.0
    note: str = ""                # a one-line description shown under the controls
    quantile: Callable = None     # quantile(p, s) -> (q_x, q_y) exactly, if known; else simulated


def _mixture(rng, n, s, p=0.1, sd=0.05):
    """Each coordinate is 0.9 N(0, sd^2) + 0.1 N(1, sd^2). The component of y copies
    the component of x with probability s, and is drawn independently otherwise,
    so the marginals are the same for every s."""
    cx = (rng.random(n) < p).astype(float)
    cy_ind = (rng.random(n) < p).astype(float)
    cy = np.where(rng.random(n) < s, cx, cy_ind)
    return cx + rng.normal(0, sd, n), cy + rng.normal(0, sd, n)


def _mixture_quantile(p, s, w=0.1, sd=0.05):
    """Both marginals are 0.9 N(0, sd^2) + 0.1 N(1, sd^2) for every s. (The simulated
    quantile would be unstable here: the 0.9 quantile falls in the gap between components.)"""
    from scipy.optimize import brentq
    cdf = lambda q: (1 - w) * stats.norm.cdf(q / sd) + w * stats.norm.cdf((q - 1) / sd) - p
    q = brentq(cdf, -1, 2)
    return q, q


MIXTURE = "Mixture (lecture example)"
JOINTS = {
    "Mixture (lecture example)": Joint(
        "Mixture (lecture example)", _mixture, "s = P(y copies x's component)",
        quantile=_mixture_quantile,
        note="X, Y each 0.9·N(0, 0.05²) + 0.1·N(1, 0.05²); with prob. s, y's component copies x's. "
             "Marginals don't depend on s."),
}


def sample_null(joint, rng, n, s):
    """(X, Y) with X ~ P and Y ~ Q independent, where P and Q are the marginals of R_s."""
    x, _ = joint.sample(rng, n, s)
    _, y = joint.sample(rng, n, s)
    return x, y


# ---------------------------------------------------------------------- plot limits
LIMIT_COVER = 0.95      # a new dataset fits inside the limits with about this probability per side
LIMIT_REPS = 4000


@lru_cache(maxsize=256)
def limits(name, n, s):
    """Axis limits for datasets of n pairs from JOINTS[name] with strength s:
    ((x_lo, x_hi), (y_lo, y_hi)), where x_hi is the LIMIT_COVER quantile of the largest x
    in a dataset of size n (and likewise for the others). They depend only on (name, n, s),
    computed from a fixed-seed simulation, so they stay put when you draw new datasets."""
    rng = np.random.default_rng(681)
    x, y = JOINTS[name].sample(rng, LIMIT_REPS * n, s)
    out = []
    for v in (x.reshape(LIMIT_REPS, n), y.reshape(LIMIT_REPS, n)):
        out.append((float(np.quantile(v.min(1), 1 - LIMIT_COVER)),
                    float(np.quantile(v.max(1), LIMIT_COVER))))
    return tuple(out)


@lru_cache(maxsize=256)
def marginal_quantiles(name, s, p=0.9):
    """(q_x, q_y): the p quantiles of the true marginals P and Q of JOINTS[name] at strength s.
    Exact when the model provides them, otherwise from a large fixed-seed simulation."""
    j = JOINTS[name]
    if j.quantile is not None:
        return tuple(float(v) for v in j.quantile(p, s))
    x, y = j.sample(np.random.default_rng(682), 400_000, s)
    return float(np.quantile(x, p)), float(np.quantile(y, p))


# The observed dataset from the slides ("Unusual observations and apparent association"),
# reproduced from generate_figures.R (set.seed(2303)). r = 0.9925.
LECTURE_X = np.array([0.99780936425776734, -0.036919335247831309, 0.016548027767650002,
                      -0.061857322086709271, 0.015683622427586013, 0.049537088936333969,
                      0.041218187265582351, 0.042883791999247828, 0.072717768901683452,
                      0.019056794553231969])
LECTURE_Y = np.array([0.99818326455809392, 0.00308597057598314, -0.04747184835586598,
                      -0.093776748597498835, 0.019736959565522537, -0.02323704744649641,
                      -0.034763562309836203, -0.019483466223991108, -0.0073029684190124332,
                      -0.027593349701918186])


# ---------------------------------------------------------------------- statistics
def cor(x, y):
    """Pearson correlation, defined as 0 when either vector is constant."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    xc, yc = x - x.mean(), y - y.mean()
    d = np.sqrt((xc @ xc) * (yc @ yc))
    return 0.0 if d == 0 else float(xc @ yc / d)


def spearman(x, y):
    """Spearman rank correlation (Pearson correlation of the ranks)."""
    return cor(stats.rankdata(x), stats.rankdata(y))


def dcor(x, y):
    """Distance correlation (Székely, Rizzo and Bakirov 2007), V-statistic version.
    It is 0 in the population only when X and Y are independent, so it can
    detect dependence that correlation misses."""
    x, y = np.asarray(x, float), np.asarray(y, float)

    def centered(v):
        a = np.abs(v[:, None] - v[None, :])
        return a - a.mean(0) - a.mean(1)[:, None] + a.mean()

    A, B = centered(x), centered(y)
    dxy, dxx, dyy = (A * B).mean(), (A * A).mean(), (B * B).mean()
    return 0.0 if dxx * dyy == 0 else float(np.sqrt(max(dxy, 0) / np.sqrt(dxx * dyy)))


STATISTICS = {                    # label -> expression in x and y
    "|correlation|": "abs(cor(x, y))",
    "|Spearman correlation|": "abs(spearman(x, y))",
    "distance correlation": "dcor(x, y)",
    "|cor(x, |y − median(y)|)|  (spread)": "abs(cor(x, abs(y - np.median(y))))",
}


def make_statistic(expr, namespace=None):
    """An expression in x and y (numpy arrays), e.g. 'abs(cor(x, y))'.
    Names from `namespace` (the notebook's variables) are available too."""
    ns = {"np": np, "stats": stats, "cor": cor, "spearman": spearman, "dcor": dcor,
          **(namespace or {})}
    f = eval("lambda x, y: " + expr, ns)
    f.label = expr
    return f


# ---------------------------------------------------------------------- the tests
def permutation_test(T, x, y, B, rng, alpha=0.05):
    """The permutation test from the slides: hold x fixed, permute y B times.
    Returns t_obs, the permuted statistics, c_hat (the 1 - alpha quantile),
    the p-value mean(T* >= t_obs), and whether t_obs > c_hat."""
    t_obs = float(T(x, y))
    t_star = np.array([T(x, rng.permutation(y)) for _ in range(B)], float)
    c_hat = float(np.quantile(t_star, 1 - alpha))
    return dict(t_obs=t_obs, t_star=t_star, c_hat=c_hat,
                p=float(np.mean(t_star >= t_obs)), reject=t_obs > c_hat)
