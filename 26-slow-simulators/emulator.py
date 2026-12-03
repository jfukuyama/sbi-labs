"""Emulator-guided ABC on the lecture-18 cubic model.

Everything the sampler does is in this file. There are two stages.

  1. Build the proposal (Pilot, Proposal)
     Draw theta from the prior and run a cheap, supplied approximate model,
         X_low = g(theta) + 0.15 r Z',
     where g is one of the mean functions in EMULATORS. Keep the cheap matches
     |X_low - x_obs| < eps, with thetas c_1, ..., c_K. The proposal is
         q(theta) = (1 - delta) * kernel estimate from c_1..c_K + delta * prior(theta),
     with one of two kernels:
         Gaussian    (1/K) sum_j N(theta; c_j, tau^2), as in the ABC-SMC proposal
         histogram   k_j / (K h) in bin j of 100 equal bins across the prior.
     If K = 0, q is the prior.

  2. Run the expensive simulator (EmulatorABC)
     Draw theta from q. A theta outside the prior is rejected without simulating.
     Otherwise simulate X from the cubic (CubicModel in abcsmc.py) and accept if
     |X - x_obs| < eps, with weight pi(theta) / q(theta) <= 1 / delta.

The tolerance is fixed for the whole run; there are no generations and no
resampling. Cheap matches only shape q; they never enter the posterior estimate.

Random numbers: the pilot and the expensive runs have their own seeds. Both are
drawn in fixed-size blocks, so a seed gives the same draws whether you step one
at a time or in batches, and the pilot keeps theta and Z' so that changing the
emulator, r or eps re-uses the same draws.
"""

import numpy as np
from scipy.stats import norm

from abcsmc import CubicModel

SQRT3 = np.sqrt(3.0)
N_BINS = 100
R_CHOICES = (0.25, 0.5, 1, 2, 4, 8)   # r values tabulated by checks/check_walkthrough.py
KERNELS = ("Gaussian", "histogram")


def cheap_mean(theta):
    """The quadratic emulator. It shares the cubic's crossings at 0 and sqrt(3)
    and its slope (-3) at 0, but has no crossing at -sqrt(3)."""
    return SQRT3 * theta * (theta - SQRT3)


def good_mean(theta):
    """The distorted-cubic emulator. Wrong coefficients and an offset, so its
    crossings (about -1.80, 0.04, 1.76) are near, not at, the true ones; it
    misses no mode."""
    return 0.85 * theta ** 3 - 2.7 * theta + 0.1


# name -> (mean function, plot label). Both are supplied approximate models.
EMULATORS = {
    "misses a mode": (cheap_mean, "√3 θ(θ − √3)"),
    "good": (good_mean, "0.85θ³ − 2.7θ + 0.1"),
}
DEFAULT_EMULATOR = "misses a mode"


def _rng(seed, stream):
    """stream 0: the cheap pilot; stream 1: the expensive runs."""
    return np.random.default_rng([int(seed), stream])


# ---------------------------------------------------------------------------
# Stage 1: cheap draws and the proposal
# ---------------------------------------------------------------------------

class Pilot:
    """Cheap draws: prior thetas and standard normal noises Z', added on demand.

    Nothing here depends on the emulator, r or eps; `outputs` and `matches`
    apply them to the draws made so far.
    """

    BLOCK = 1000

    def __init__(self, model, seed=1):
        self.model, self.seed = model, seed
        self._rng = _rng(seed, 0)
        self._theta, self._z = np.empty(0), np.empty(0)
        self.n = 0

    def __len__(self):
        return self.n

    def extend(self, n):
        self.n += int(n)
        while len(self._theta) < self.n:
            m = self.model
            self._theta = np.r_[self._theta, self._rng.uniform(m.low, m.high, self.BLOCK)]
            self._z = np.r_[self._z, self._rng.standard_normal(self.BLOCK)]

    @property
    def theta(self):
        return self._theta[:self.n]

    @property
    def z(self):
        return self._z[:self.n]

    def outputs(self, r, emulator=DEFAULT_EMULATOR):
        mean = EMULATORS[emulator][0]
        return mean(self.theta) + self.model.sigma * r * self.z

    def matches(self, r, eps, emulator=DEFAULT_EMULATOR):
        return np.abs(self.outputs(r, emulator) - self.model.x_obs[0]) < eps


class Proposal:
    """q = (1 - delta) * kernel estimate from the cheap matches + delta * prior.

    Holds its own copy of the cheap-match thetas, so it stays fixed when the
    pilot grows.
    """

    def __init__(self, centers, kernel="Gaussian", tau=0.1, delta=0.2, model=None):
        self.model = model if model is not None else CubicModel()
        if kernel not in KERNELS:
            raise ValueError(f"kernel must be one of {KERNELS}")
        if not 0 < delta <= 1:
            raise ValueError("delta must be in (0, 1]")
        self.centers = np.array(centers, dtype=float)
        self.K = len(self.centers)
        self.kernel, self.tau, self.delta = kernel, float(tau), float(delta)
        self.fallback = self.K == 0           # no cheap matches: q is the prior
        m = self.model
        self.edges = np.linspace(m.low, m.high, N_BINS + 1)
        self.h = self.edges[1] - self.edges[0]
        self.k = np.bincount(self._bin(self.centers), minlength=N_BINS)
        self._cdf = np.cumsum(self.k) / max(self.K, 1)
        if self.K:
            self._cdf[-1] = 1.0

    @property
    def share_kernel(self):
        """Weight on the kernel part: 1 - delta, or 0 if there are no cheap matches."""
        return 0.0 if self.fallback else 1 - self.delta

    def _bin(self, theta):
        j = np.floor((np.asarray(theta) - self.model.low) / self.h).astype(int)
        return np.clip(j, 0, N_BINS - 1)

    def prior(self, theta):
        m = self.model
        theta = np.asarray(theta, dtype=float)
        return np.where((theta >= m.low) & (theta <= m.high), 1 / (m.high - m.low), 0.0)

    def kernel_pdf(self, theta):
        """The kernel estimate alone (integrates to 1)."""
        theta = np.atleast_1d(np.asarray(theta, dtype=float))
        if self.fallback:
            return np.zeros_like(theta)
        if self.kernel == "histogram":
            m = self.model
            inside = (theta >= m.low) & (theta <= m.high)
            return np.where(inside, self.k[self._bin(theta)] / (self.K * self.h), 0.0)
        out = np.empty(len(theta))
        c = self.centers
        for s in range(0, len(theta), 2000):            # chunks keep memory bounded
            out[s:s + 2000] = norm.pdf(theta[s:s + 2000, None], c[None, :], self.tau).mean(1)
        return out

    def pdf(self, theta):
        return self.share_kernel * self.kernel_pdf(theta) + \
            (1 - self.share_kernel) * self.prior(theta)

    def draw(self, u_mix, u_idx, u_pos, g):
        """theta from q, given uniforms u_mix, u_idx, u_pos and a standard normal g."""
        m = self.model
        from_prior = u_mix >= self.share_kernel
        theta = m.low + (m.high - m.low) * u_pos
        if not self.fallback:
            k = ~from_prior
            if self.kernel == "histogram":
                j = np.minimum(np.searchsorted(self._cdf, u_idx[k], side="right"), N_BINS - 1)
                theta[k] = self.edges[j] + self.h * u_pos[k]
            else:
                j = np.minimum((u_idx[k] * self.K).astype(int), self.K - 1)
                theta[k] = self.centers[j] + self.tau * g[k]
        return theta

    def region_masses(self, n_grid=4001):
        """Mass of q in each of the three mode regions (and outside the prior)."""
        m = self.model
        g = np.linspace(m.low, m.high, n_grid)
        dens = self.pdf(g)
        cells = m.cell(g[:, None])
        inside = np.trapezoid(dens, g)
        mass = np.array([np.trapezoid(np.where(cells == k, dens, 0), g) for k in range(3)])
        return mass, 1 - inside

    def describe(self):
        if self.fallback:
            return "the prior (no cheap matches yet)"
        part = (f"Gaussian kernels, τ = {self.tau:g}" if self.kernel == "Gaussian"
                else f"histogram, {N_BINS} bins")
        return f"{part}, δ = {self.delta:g}, from K = {self.K:,} cheap matches"


def build_proposal(pilot, r, eps, kernel="Gaussian", tau=0.1, delta=0.2,
                   emulator=DEFAULT_EMULATOR):
    match = pilot.matches(r, eps, emulator)
    return Proposal(pilot.theta[match], kernel, tau, delta, pilot.model)


# ---------------------------------------------------------------------------
# Stage 2: expensive runs from the proposal
# ---------------------------------------------------------------------------

class EmulatorABC:
    """Importance-sampled rejection ABC: propose from q, run the true simulator.

    Parameters
    ----------
    proposal : Proposal (fixed for the run)
    eps : tolerance (normally the one used to build the proposal)
    seed : the expensive-run seed
    """

    def __init__(self, proposal, eps=0.2, seed=1, block_size=256):
        self.proposal = proposal
        self.model = proposal.model
        self.eps, self.seed = float(eps), seed
        self.delta = proposal.delta
        self.block_size = int(block_size)
        self.rng = _rng(seed, 1)
        self._buf, self._pos = None, 0
        self._blocks = {k: [] for k in ("theta", "inside", "x", "q", "accepted", "w")}
        self._cache = None

    def _draw_block(self):
        B, rng = self.block_size, self.rng
        self._buf = (rng.random(B), rng.random(B), rng.random(B),
                     rng.standard_normal(B), rng.standard_normal(B))
        self._pos = 0

    def propose(self, n=1):
        """Make n proposals. The same routine serves +1 and batches."""
        m, prop = self.model, self.proposal
        parts = [[] for _ in range(5)]
        need = int(n)
        while need > 0:
            if self._buf is None or self._pos >= self.block_size:
                self._draw_block()
            e = min(self.block_size, self._pos + need)
            for out, arr in zip(parts, self._buf):
                out.append(arr[self._pos:e])
            need -= e - self._pos
            self._pos = e
        u_mix, u_idx, u_pos, g, z = (np.concatenate(p) for p in parts)

        theta = prop.draw(u_mix, u_idx, u_pos, g)
        inside = (theta >= m.low) & (theta <= m.high)
        x = np.full(len(theta), np.nan)
        x[inside] = m.simulate(theta[inside, None], z[inside, None])[:, 0]
        acc = np.zeros(len(theta), bool)
        acc[inside] = m.distance(x[inside, None]) < self.eps
        qv = prop.pdf(theta)
        w = np.zeros(len(theta))
        w[acc] = prop.prior(theta[acc]) / qv[acc]
        for k, v in zip(("theta", "inside", "x", "q", "accepted", "w"),
                        (theta, inside, x, qv, acc, w)):
            self._blocks[k].append(v)
        self._cache = None
        return n

    def draws(self):
        """All proposals as arrays: theta, inside, x, q, accepted, w."""
        if self._cache is None:
            if self._blocks["theta"]:
                self._cache = {k: np.concatenate(v) for k, v in self._blocks.items()}
            else:
                self._cache = {k: np.empty(0, dtype=bool if k in ("accepted", "inside")
                                           else float) for k in self._blocks}
        return self._cache

    @property
    def n_proposals(self):
        return len(self.draws()["theta"])

    @property
    def n_expensive(self):
        return int(self.draws()["inside"].sum())

    def matches(self):
        """(theta, w) of the expensive matches, w unnormalized."""
        d = self.draws()
        return d["theta"][d["accepted"]], d["w"][d["accepted"]]

    def summary(self):
        theta, w = self.matches()
        n, n_acc = self.n_expensive, len(theta)
        out = dict(proposals=self.n_proposals, outside=self.n_proposals - n,
                   expensive_calls=n, expensive_matches=n_acc,
                   acc_rate=n_acc / n if n else np.nan,
                   ess=np.nan, ess_per_call=np.nan,
                   masses=np.full(3, np.nan), raw_shares=np.full(3, np.nan))
        if n_acc:
            ess = w.sum() ** 2 / (w ** 2).sum()
            cells = self.model.cell(theta[:, None])
            out.update(ess=ess, ess_per_call=ess / n,
                       masses=np.bincount(cells, weights=w, minlength=3) / w.sum(),
                       raw_shares=np.bincount(cells, minlength=3) / n_acc)
        return out

    # -- exact curves (plots and checks only; the sampler never uses them) ------
    def expected_raw_density(self, grid):
        """Density of an accepted theta before weighting: q(theta) P(accept | theta),
        normalized."""
        d = self.proposal.pdf(grid) * self.model.acceptance_prob(grid, self.eps)
        return d / np.trapezoid(d, grid)


def run(n_pilot=50_000, r=1, eps=0.2, kernel="Gaussian", tau=0.1, delta=0.2,
        emulator=DEFAULT_EMULATOR, pilot_seed=1, seed=1, n=0, model=None):
    """Both stages in one call (for checks and scripts)."""
    model = model if model is not None else CubicModel()
    pilot = Pilot(model, pilot_seed)
    pilot.extend(n_pilot)
    prop = build_proposal(pilot, r, eps, kernel, tau, delta, emulator)
    abc = EmulatorABC(prop, eps, seed)
    if n:
        abc.propose(n)
    return abc
