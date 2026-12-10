"""The lecture-28 temperature model, solved by simulation and by calculation.

Everything numerical is in this file; app.py only draws and wires up buttons.

Model (degrees C). N(m, P) means mean m and VARIANCE P. All noise terms are
independent of each other and of Z_0:

    Z_0 ~ N(m0, P0)
    Z_t = Z_{t-1} + eta_t,    eta_t ~ N(0, q)       t = 1, ..., T
    X_t = Z_t + eps_t,        eps_t ~ N(0, r)

q = 0 is the fixed-quantity model: Z_t = Z_0 = theta for every t, and the
readings are conditionally iid given theta.

Two methods target the same distribution, Z_t | x_1, ..., x_t:

  ParticleFilter  simulation: build a new weighted population one particle at a
                  time (draw from the previous population in proportion to
                  weight, move it with the transition model, weight it by the
                  likelihood of the new reading)
  ExactFilter     calculation: the distribution stays Gaussian, so carry one
                  mean and one variance (the Kalman filter)

Random numbers come from independent streams spawned from one seed: the data
use one, the particles another. Changing N or the particle seed never changes
the readings. The particle filter draws the same random numbers at each step
whatever the readings are, so readings after time t cannot change anything
through time t. Those random numbers are drawn when a time step begins, so
building the population one particle at a time or all at once gives the same
result.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Model:
    q: float = 0.36       # variance of the change between readings
    r: float = 1.44       # variance of the thermometer error
    m0: float = 15.0
    P0: float = 4.0

    def __post_init__(self):
        if not self.r > 0:
            raise ValueError("r must be positive")
        if not self.q >= 0:
            raise ValueError("q must be nonnegative")
        if not self.P0 > 0:
            raise ValueError("P0 must be positive")


def _rng(seed, stream):
    """Independent generators: stream 0 for data, stream 1 for particles."""
    return np.random.default_rng([stream, seed])


def simulate_data(model, T, seed):
    """Actual temperatures z[0..T] and readings x[1..T] (x[0] is nan)."""
    rng = _rng(seed, 0)
    z0 = model.m0 + np.sqrt(model.P0) * rng.standard_normal()
    eta = rng.standard_normal(T)
    eps = rng.standard_normal(T)
    z = np.empty(T + 1)
    z[0] = z0
    z[1:] = z0 if model.q == 0 else z0 + np.cumsum(np.sqrt(model.q) * eta)
    x = np.full(T + 1, np.nan)
    x[1:] = z[1:] + np.sqrt(model.r) * eps
    return z, x


def shuffled_readings(x, seed=0):
    """The same readings in a random order (x[0] stays nan)."""
    out = x.copy()
    out[1:] = np.random.default_rng([2, seed]).permutation(x[1:])
    return out


# ---------------------------------------------------------------------------
# Simulation: the particle filter
# ---------------------------------------------------------------------------

def normalize_log_weights(logw):
    """w_i = exp(logw_i - c) / sum_j exp(logw_j - c), with c the maximum."""
    logw = np.asarray(logw, dtype=float)
    w = np.exp(logw - logw.max())
    return w / w.sum()


def draw_indices(w, u):
    """One index per uniform u_j, with P(index = i) = w[i] (inverse CDF)."""
    cdf = np.cumsum(w)
    cdf[-1] = np.inf                      # guard against rounding in the last sum
    return np.searchsorted(cdf, u, side="right")


def weighted_summary(z, w):
    """Mean, variance and central 90% interval of a weighted population."""
    mean = np.sum(w * z)
    var = np.sum(w * (z - mean) ** 2)
    order = np.argsort(z)
    cw = np.cumsum(w[order])
    lo = z[order][min(np.searchsorted(cw, 0.05), len(z) - 1)]
    hi = z[order][min(np.searchsorted(cw, 0.95), len(z) - 1)]
    return {"mean": mean, "var": var, "lo": lo, "hi": hi}


def weighted_histogram(z, w, edges):
    """Bar heights with total area one (weights renormalized within the bins)."""
    h, _ = np.histogram(z, bins=edges, weights=w)
    return h / (h.sum() * np.diff(edges))


class ParticleFilter:
    """Sequential particle filter, built one particle at a time.

    The current population is (z, w): locations and normalized weights. For a
    new reading x_t, each new particle j = 1..N is made by

      ancestor  draw an index a_j from the current population, P(a_j = i) = w_i
      move      z_new_j = z_{a_j} + sqrt(q) e_j,  e_j ~ N(0, 1)
      weight    w_new_j proportional to exp(-(x_t - z_new_j)^2 / 2r)

    and the new weighted population replaces the old one. The reading is passed
    in only at the weighting step, so the filter never sees a reading before it
    is revealed. begin() draws all the random numbers for the step, so making
    the particles one at a time (substep) or all at once (finish) agrees.
    """

    STAGES = ("ancestor", "density", "move", "weight")

    def __init__(self, model, N, seed):
        self.model, self.N = model, N
        self.rng = _rng(seed, 1)
        self.z = model.m0 + np.sqrt(model.P0) * self.rng.standard_normal(N)
        self.w = np.full(N, 1 / N)
        self.building = False

    def begin(self):
        """Start a new population: fix the ancestors and the moves."""
        u = self.rng.random(self.N)
        e = self.rng.standard_normal(self.N)    # drawn even if q = 0, to keep streams aligned
        self.prev_z, self.prev_w = self.z, self.w
        self.anc = draw_indices(self.w, u)
        self.new_z = self.z[self.anc] + (np.sqrt(self.model.q) * e if self.model.q > 0 else 0.0)
        self.new_logw = np.full(self.N, np.nan)
        self.k, self.stage = -1, "weight"       # particle in focus, and its last stage done
        self.building = True

    def done_count(self):
        """New particles completed so far."""
        return self.k + 1 if self.stage == "weight" else self.k

    def substep(self, xt):
        """Advance the particle in focus by one stage (or start the next one).

        Returns True when the whole new population is complete.
        """
        q0 = self.model.q == 0
        if self.stage == "weight":
            self.k, self.stage = self.k + 1, "ancestor"
        elif self.stage == "ancestor":
            self.stage = "move" if q0 else "density"   # q = 0: nothing random to show
        elif self.stage == "density":
            self.stage = "move"
        else:
            self.stage = "weight"
            self.new_logw[self.k] = -((xt - self.new_z[self.k]) ** 2) / (2 * self.model.r)
        return self.k == self.N - 1 and self.stage == "weight"

    def finish(self, xt):
        """Complete every remaining particle and adopt the new population."""
        self.new_logw = -((xt - self.new_z) ** 2) / (2 * self.model.r)
        self.k, self.stage = self.N - 1, "weight"
        self.z = self.new_z
        self.w = normalize_log_weights(self.new_logw)
        self.building = False
        return weighted_summary(self.z, self.w)


# ---------------------------------------------------------------------------
# Calculation: the distribution stays Gaussian (Kalman filter)
# ---------------------------------------------------------------------------

def exact_predict(m, P, q):
    """Z_t | x_1..x_{t-1} ~ N(m, V) with V = P + q."""
    return m, P + q


def exact_update(m, V, r, xt):
    """k = V / (V + r);  m_new = m + k (x_t - m);  P_new = V r / (V + r)."""
    k = V / (V + r)
    return m + k * (xt - m), V * r / (V + r), k


def fixed_posterior(model, readings):
    """q = 0, all readings at once: P_t = (1/P0 + t/r)^-1, m_t = P_t (m0/P0 + sum x / r)."""
    t = len(readings)
    P = 1 / (1 / model.P0 + t / model.r)
    return P * (model.m0 / model.P0 + np.sum(readings) / model.r), P


# ---------------------------------------------------------------------------
# Both methods, one step at a time
# ---------------------------------------------------------------------------

class Run:
    """One dataset; the particle filter and the exact filter, advanced together.

    phase 'prior'    Z_0 before any readings
          'predict'  Z_t given x_1..x_{t-1}: the new particles are being built
                     (pf.k, pf.stage say how far)
          'weight'   Z_t given x_1..x_t: the new weighted population is complete

    Recorded as each step happens and never recomputed:
      particle[t]  weighted particle summary for Z_t | x_1..x_t
      pred[t]      exact (m, V) for Z_t | x_1..x_{t-1}
      filt[t]      exact (m, P, k) for Z_t | x_1..x_t
      weighted     the weighted particle population (z, w) at the latest update
    """

    def __init__(self, model, N, x, z_true, filter_seed=1):
        self.model, self.N = model, N
        self.x, self.z_true = x, z_true
        self.T = len(x) - 1
        self.pf = ParticleFilter(model, N, filter_seed)
        self.t, self.phase = 0, "prior"
        self.particle = {0: weighted_summary(self.pf.z, self.pf.w)}
        self.pred = {}
        self.filt = {0: (model.m0, model.P0, None)}
        self.weighted = (self.pf.z, self.pf.w)

    def reading_seen(self):
        """Has x_t been used yet (by any particle's weight)?"""
        if self.phase == "weight":
            return True
        return self.phase == "predict" and self.pf.done_count() > 0

    def revealed_through(self):
        """Readings x_1..x_k are visible, k as returned."""
        return self.t if self.reading_seen() else self.t - 1

    def _begin(self):
        if self.phase == "predict" or self.t == self.T:
            return False
        self.t += 1
        self.pf.begin()
        m, P, _ = self.filt[self.t - 1]
        self.pred[self.t] = exact_predict(m, P, self.model.q)
        self.phase = "predict"
        return True

    def _complete(self):
        xt = self.x[self.t]
        self.particle[self.t] = self.pf.finish(xt)
        self.weighted = (self.pf.z, self.pf.w)
        m, V = self.pred[self.t]
        self.filt[self.t] = exact_update(m, V, self.model.r, xt)
        self.phase = "weight"

    def step(self):
        """Coarse step: begin the next time step, or complete the population."""
        if self.phase == "predict":
            self._complete()
            return True
        return self._begin()

    def substep(self):
        """One stage of one new particle. If the population is complete, this
        starts the next time step instead (no particle is made yet)."""
        if self.phase != "predict":
            return self._begin()
        if self.pf.substep(self.x[self.t]):
            self._complete()
        return True

    def next_particle(self):
        """Complete the next new particle (or the one in progress)."""
        if self.phase != "predict" and not self._begin():
            return False
        self.substep()
        while self.phase == "predict" and self.pf.stage != "weight":
            self.substep()
        return True

    def finish_population(self):
        """Complete every remaining new particle at this time step."""
        if self.phase != "predict" and not self._begin():
            return False
        self._complete()
        return True

    def advance_to(self, t, phase):
        while not (self.t == t and self.phase == phase) and self.step():
            pass

    def exact_now(self):
        """(mean, variance) of the exact distribution at the current checkpoint."""
        if self.phase == "predict":
            return self.pred[self.t]
        m, P, _ = self.filt[self.t]
        return m, P
