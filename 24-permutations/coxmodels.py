"""Cox's (1958) two-instrument example: the model, the two tests, and their power.

A fair coin chooses an instrument. Instrument i measures with error N(0, sigma_i^2),
and we know which one was used. One measurement:

    I ~ Bernoulli(1/2) over {1, 2}        (which instrument; its distribution is free of theta)
    X | I = i  ~  N(theta, sigma_i^2),    sigma_1 << sigma_2 known

Test H0: theta = 0 against H1: theta = theta1 > 0 at level alpha. The three tests of the
slides (test keys in brackets):

method 1 [ignore_z]       ignore which instrument was used: one cutoff c for both, with
                          P0(X > c) = alpha under the mixture (1/2) N(0, s1^2) + (1/2) N(0, s2^2)
method 2 [conditional]    size alpha within each instrument:  reject if X > z_{1-alpha} sigma_i
method 3 [most_powerful]  Neyman-Pearson over the whole experiment: reject if the likelihood
                          ratio is large. Within instrument i the ratio is
                              exp{(theta1 x - theta1^2 / 2) / sigma_i^2},
                          so the test rejects if X > c_i with c_i = sigma_i^2 t / theta1 + theta1 / 2
                          for one t chosen so that the overall size (alpha_1 + alpha_2) / 2 = alpha.

Everything is in standardized units z = x / sigma_i where convenient: the conditional
test rejects when z > z_{1-alpha} on either instrument; method 3 uses a
different cutoff on each. Methods 1 and 3 both have size alpha only on average over the coin.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

PRECISE, IMPRECISE = 0, 1
NAMES = ("precise", "imprecise")


@dataclass(frozen=True)
class Setup:
    sigma1: float = 1.0          # precise instrument
    sigma2: float = 10.0         # imprecise instrument
    theta1: float = 1.5          # the alternative the test is built for
    alpha: float = 0.05

    @property
    def sigmas(self):
        return np.array([self.sigma1, self.sigma2])


TESTS = ("ignore_z", "conditional", "most_powerful")


# ---------------------------------------------------------------------- the three tests
def ignore_z_cutoffs(s: Setup):
    """One cutoff c on the x scale for both instruments, size alpha under the mixture;
    returned on the z = x / sigma_i scale like the others."""
    sig = s.sigmas
    c = brentq(lambda c: 0.5 * norm.sf(c / sig).sum() - s.alpha, 0, 20 * sig.max(), xtol=1e-12)
    return c / sig


def conditional_cutoffs(s: Setup):
    """Cutoffs on the z = x / sigma_i scale, one per instrument."""
    z = norm.isf(s.alpha)
    return np.array([z, z])


def most_powerful_cutoffs(s: Setup):
    """Neyman-Pearson cutoffs on the z = x / sigma_i scale, one per instrument."""
    sig, th = s.sigmas, s.theta1

    def z_of(t):
        return (sig ** 2 * t / th + th / 2) / sig

    def excess(t):
        return 0.5 * norm.sf(z_of(t)).sum() - s.alpha

    lo, hi = -1.0, 1.0
    while excess(lo) < 0:
        lo *= 2
    while excess(hi) > 0:
        hi *= 2
    return z_of(brentq(excess, lo, hi, xtol=1e-12))


def cutoffs(s: Setup, test):
    return {"ignore_z": ignore_z_cutoffs, "conditional": conditional_cutoffs,
            "most_powerful": most_powerful_cutoffs}[test](s)


def split_cutoffs(s: Setup, alpha1):
    """Any test that rejects X > c_i on each instrument and has overall size alpha
    spends alpha1 on the precise instrument and alpha2 = 2 alpha - alpha1 on the other."""
    alpha2 = 2 * s.alpha - alpha1
    return np.array([norm.isf(alpha1), norm.isf(alpha2)])


# ---------------------------------------------------------------------- operating characteristics
def reject_prob(s: Setup, z_cut, theta):
    """P(reject | instrument i, theta) for each instrument: P(X / sigma_i > z_cut_i)."""
    return norm.sf(np.asarray(z_cut) - theta / s.sigmas)


def overall(s: Setup, z_cut, theta):
    """P(reject | theta), averaging over the coin."""
    return reject_prob(s, z_cut, theta).mean()


def conditional_pvalue(s: Setup, instrument, x):
    return float(norm.sf(x / s.sigmas[instrument]))


def ignore_z_pvalue(s: Setup, instrument, x):
    """P0(X > x) under the mixture, whichever instrument was used."""
    return float(0.5 * norm.sf(x / s.sigmas).sum())


def most_powerful_pvalue(s: Setup, instrument, x):
    """Smallest alpha at which the Neyman-Pearson test rejects: the probability under H0,
    over both instruments, of a likelihood ratio at least as large as the observed one."""
    sig, th = s.sigmas, s.theta1
    t = (th * x - th ** 2 / 2) / sig[instrument] ** 2          # observed log likelihood ratio
    return float(0.5 * norm.sf((sig ** 2 * t / th + th / 2) / sig).sum())


# ---------------------------------------------------------------------- simulation
def simulate(s: Setup, theta, n, rng):
    """n repetitions of the experiment: instrument (0 or 1) and measurement x."""
    inst = rng.integers(0, 2, size=n)
    x = theta + s.sigmas[inst] * rng.standard_normal(n)
    return inst, x


def decide(s: Setup, inst, x, test):
    return x / s.sigmas[inst] > cutoffs(s, test)[inst]
