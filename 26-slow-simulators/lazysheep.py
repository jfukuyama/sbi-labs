"""Lazy ABC for one sheep walking toward a patch of grass, measured twice by GPS.

Model
-----
The sheep starts at (0, 0) facing south, away from the patch at (0, 24). It walks
at speed 1 for T = 16 time units, in straight lines between turns. Waiting times
between turns are Exponential(mean 2). At a turn, with current heading phi and
bearing psi from the sheep's current position to the patch, the new heading is

    p(h | phi, psi, beta)  ∝  exp{ 8 cos(h - phi) + beta cos(h - psi) },

i.e. von Mises with mean arg(v) and concentration |v|, v = 8 e^{i phi} + beta e^{i psi}.
Prior: beta ~ Uniform(0, 16).

Data and ABC
------------
GPS fixes of the sheep's position at t = 8 and t = 16. A simulated outing matches
if both simulated positions are within eps of the fixes:
    max(|X_8 - x_8|, |X_16 - x_16|) < eps.

Lazy ABC
--------
Simulate to the checkpoint t = 4, a quarter of the way. If the run can no longer
match (it is too far from one of the fixes to get within eps of it in time),
stop: c = 0, which is exact because such a run has probability 0 of matching. Otherwise estimate the chance p_hat that it
will match (a small regression tree fitted to a pilot of completed runs) and
continue with probability c = min(1, max(0.1, lambda sqrt(p_hat))), with lambda
chosen on a separate validation batch. A continued match gets weight 1/c; a
stopped run or a miss gets 0. With c = 1 for every run this is ordinary ABC.

Restarting the exponential turn clock at the checkpoint is exact, by memorylessness.

Random streams: the observed track, the pilot, the validation batch, the reference
run, the two example paths and the interactive sampler use separate seeds. In the
interactive sampler, run i's first leg (to t = 4), coin and remainder each have their
own stream, so a stopped run never draws a remainder, and lazy and ordinary ABC with
the same seed see the same beta, the same first legs and the same remainders.
"""

import math

import numpy as np

PATCH = (0.0, 24.0)
T_END, T_CHECK = 16.0, 4.0
F_CHECK = T_CHECK / T_END        # share of an outing's work done before the checkpoint
FIX_TIMES = (8.0, 16.0)
MEAN_WAIT = 2.0
PERSIST = 8.0
BETA_MAX = 16.0
EPS = 3.0
H0 = -math.pi / 2                # start facing south, away from the patch
D0 = math.hypot(*PATCH)          # initial distance to the patch, 24

# seeds of the separate random streams
OBS_SEED = 3                     # observed track (found by find_observed_seed)
OBS_BETA = 7.0                   # generating beta, hidden during inference
PILOT_SEED, VAL_SEED, REF_SEED, EXAMPLE_SEED = 101, 102, 103, 104
N_PILOT, N_VAL, N_REF = 20_000, 20_000, 200_000


# ---------------------------------------------------------------------------
# Simulation, one run (used for paths and the interactive sampler)
# ---------------------------------------------------------------------------

def turn(rng, x, y, phi, beta, patch=PATCH, persist=PERSIST):
    psi = math.atan2(patch[1] - y, patch[0] - x)
    vx = persist * math.cos(phi) + beta * math.cos(psi)
    vy = persist * math.sin(phi) + beta * math.sin(psi)
    kappa = math.hypot(vx, vy)
    if kappa == 0:
        return rng.uniform(-math.pi, math.pi)
    return float(rng.vonmises(math.atan2(vy, vx), kappa))


def run_segment(rng, state, t_end, beta, path=None, patch=PATCH, persist=PERSIST):
    """Walk from state = (x, y, heading, t) to time t_end.

    The turn clock starts afresh at state's t. If `path` is a list, the vertices
    (t, x, y) are appended to it (the start is not). Returns the new state.
    """
    x, y, h, t = state
    while True:
        w = rng.exponential(MEAN_WAIT)
        step = min(w, t_end - t)
        x += step * math.cos(h)
        y += step * math.sin(h)
        t += step
        if path is not None:
            path.append((t, x, y))
        if t >= t_end:
            return (x, y, h, t_end)
        h = turn(rng, x, y, h, beta, patch, persist)


def distance(x, y, point=PATCH):
    return math.hypot(point[0] - x, point[1] - y)


START = (0.0, 0.0, H0, 0.0)      # x, y, heading, t


def full_path(rng, beta, patch=PATCH, start=START):
    path = [(0.0, start[0], start[1])]
    run_segment(rng, start, T_END, beta, path, patch)
    return np.array(path)


def gps_fixes(path, times=FIX_TIMES):
    """Positions at the given times, interpolated along the straight runs."""
    path = np.asarray(path)
    ts = np.asarray(times, dtype=float)
    return np.column_stack([ts, np.interp(ts, path[:, 0], path[:, 1]),
                            np.interp(ts, path[:, 0], path[:, 2])])


# ---------------------------------------------------------------------------
# Observed sheep
# ---------------------------------------------------------------------------

# The classroom preset's GPS fixes (x, y) at t = 8 and t = 16, frozen. They were
# simulated by simulate_observed(OBS_SEED) at beta = 7; that seed was selected for
# illustration by find_observed_seed (see there).
OBS_FIXES = np.array([[-2.200478, -6.998787], [-6.685874, -2.296801]])


def simulate_observed(seed=OBS_SEED, beta=OBS_BETA):
    path = full_path(np.random.default_rng([seed, 999]), beta)
    return dict(path=path, fixes=gps_fixes(path))


def observed_track():
    """The frozen observed sheep: GPS fixes at t = 8 and t = 16."""
    return dict(fixes=np.column_stack([FIX_TIMES, OBS_FIXES]))


def find_observed_seed(beta=OBS_BETA, start=0, min_rate=0.015):
    """The first seed whose sheep visibly turns back (the t = 8 fix at least 2 south
    of the start, the t = 16 fix at least 4 north of the t = 8 fix) and whose fixes
    ordinary ABC can match at eps = 3 for at least 1.5% of prior draws."""
    seed = start
    while True:
        f = simulate_observed(seed, beta)["fixes"][:, 1:]
        if f[0, 1] < -2 and f[1, 1] > f[0, 1] + 4:
            d = simulate_many(20_000, 7, f)
            if match(d, EPS).mean() >= min_rate:
                return seed
        seed += 1


# ---------------------------------------------------------------------------
# Features at the checkpoint, and certain misses
# ---------------------------------------------------------------------------

FEATURES = ("beta", "slack to fix 1", "heading toward fix 1", "slack to fix 2")


def checkpoint_features(x, y, h, beta, fixes=OBS_FIXES):
    """At the checkpoint: slack to fix k = time left until fix k minus the distance
    to it (how much spare walking the sheep has); cosine of the angle between the
    heading and the bearing to the first fix. Works on scalars or arrays."""
    (x8, y8), (x16, y16) = fixes
    slack1 = (FIX_TIMES[0] - T_CHECK) - np.hypot(x8 - x, y8 - y)
    align1 = np.cos(h - np.arctan2(y8 - y, x8 - x))
    slack2 = (FIX_TIMES[1] - T_CHECK) - np.hypot(x16 - x, y16 - y)
    return slack1, align1, slack2


def certain_miss(slack1, slack2, eps):
    """Runs that cannot match: too far from a fix to get within eps of it in time."""
    return (np.asarray(slack1) <= -eps) | (np.asarray(slack2) <= -eps)


# ---------------------------------------------------------------------------
# Simulation, many runs at once (pilot, validation, reference)
# ---------------------------------------------------------------------------

def run_segment_many(rng, beta, state, t_end, patch=PATCH, persist=PERSIST):
    """Vectorized run_segment for arrays. state = (x, y, h, t) arrays; returns new arrays."""
    x, y, h, t = (np.array(a, dtype=float) for a in state)
    active = np.flatnonzero(t < t_end)
    while len(active):
        w = rng.exponential(MEAN_WAIT, len(active))
        step = np.minimum(w, t_end - t[active])
        x[active] += step * np.cos(h[active])
        y[active] += step * np.sin(h[active])
        t[active] += step
        go = w < t_end - (t[active] - step)
        active = active[go]
        if not len(active):
            break
        xa, ya, ha = x[active], y[active], h[active]
        psi = np.arctan2(patch[1] - ya, patch[0] - xa)
        vx = persist * np.cos(ha) + beta[active] * np.cos(psi)
        vy = persist * np.sin(ha) + beta[active] * np.sin(psi)
        h[active] = rng.vonmises(np.arctan2(vy, vx), np.hypot(vx, vy))  # kappa 0: uniform
    t[:] = np.maximum(t, t_end)
    return x, y, h, t


def simulate_many(n, seed, fixes=OBS_FIXES):
    """n completed prior-predictive outings: checkpoint features, and the distances
    of the positions at t = 8 and t = 16 from the two fixes."""
    rng = np.random.default_rng(seed)
    beta = rng.uniform(0, BETA_MAX, n)
    z = np.zeros(n)
    sc = run_segment_many(rng, beta, (z, z, np.full(n, H0), z), T_CHECK)
    slack1, align1, slack2 = checkpoint_features(sc[0], sc[1], sc[2], beta, fixes)
    s8 = run_segment_many(rng, beta, sc, FIX_TIMES[0])
    s16 = run_segment_many(rng, beta, s8, T_END)
    d1 = np.hypot(s8[0] - fixes[0][0], s8[1] - fixes[0][1])
    d2 = np.hypot(s16[0] - fixes[1][0], s16[1] - fixes[1][1])
    return dict(beta=beta, slack1=slack1, align1=align1, slack2=slack2, d1=d1, d2=d2)


def match(d, eps):
    return np.maximum(d["d1"], d["d2"]) < eps


# ---------------------------------------------------------------------------
# The continuation predictor: a small regression tree
# ---------------------------------------------------------------------------

class Tree:
    """Regression tree for P(match | features) with smoothed leaves.

    Splits minimize the squared error of the 0/1 outcome; each leaf predicts
    (matches + m * overall rate) / (n + m).
    """

    def __init__(self, max_depth=4, min_leaf=150, n_thresholds=32, m_smooth=20):
        self.max_depth, self.min_leaf = max_depth, min_leaf
        self.n_thresholds, self.m = n_thresholds, m_smooth

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        self.base = y.mean()
        self.root = self._grow(X, y, 0)
        return self

    def _grow(self, X, y, depth):
        leaf = {"p": (y.sum() + self.m * self.base) / (len(y) + self.m), "n": len(y)}
        if depth >= self.max_depth or len(y) < 2 * self.min_leaf:
            return leaf
        best = None
        sse0 = ((y - y.mean()) ** 2).sum()
        for f in range(X.shape[1]):
            qs = np.unique(np.quantile(X[:, f], np.linspace(0, 1, self.n_thresholds + 2)[1:-1]))
            for thr in qs:
                left = X[:, f] < thr
                nl = left.sum()
                if nl < self.min_leaf or len(y) - nl < self.min_leaf:
                    continue
                sl, sr = y[left].sum(), y[~left].sum()
                sse = (sl - sl ** 2 / nl) + (sr - sr ** 2 / (len(y) - nl))  # 0/1 outcome
                if best is None or sse < best[0]:
                    best = (sse, f, thr)
        if best is None or best[0] >= sse0 - 1e-9:
            return leaf
        _, f, thr = best
        left = X[:, f] < thr
        return {"f": f, "thr": thr, "n": len(y),
                "lo": self._grow(X[left], y[left], depth + 1),
                "hi": self._grow(X[~left], y[~left], depth + 1)}

    def predict(self, X):
        X = np.atleast_2d(np.asarray(X, float))
        out = np.empty(len(X))
        self._fill(self.root, X, np.arange(len(X)), out)
        return out

    def _fill(self, node, X, idx, out):
        if "p" in node:
            out[idx] = node["p"]
            return
        lo = X[idx, node["f"]] < node["thr"]
        self._fill(node["lo"], X, idx[lo], out)
        self._fill(node["hi"], X, idx[~lo], out)

    def describe(self, node=None, indent=""):
        node = self.root if node is None else node
        if "p" in node:
            return f"{indent}p̂ = {node['p']:.3f}  (n = {node['n']})\n"
        name = FEATURES[node["f"]]
        return (f"{indent}{name} < {node['thr']:.2f}:\n"
                + self.describe(node["lo"], indent + "  ")
                + f"{indent}{name} ≥ {node['thr']:.2f}:\n"
                + self.describe(node["hi"], indent + "  "))


def features(d):
    return np.column_stack([d["beta"], d["slack1"], d["align1"], d["slack2"]])


C_MIN = 0.1
LAMBDAS = tuple(np.round(np.geomspace(0.5, 8, 21), 3))


def continue_prob(p_hat, lam):
    """c = min(1, max(0.1, lambda sqrt(p_hat))); lam = inf means always continue."""
    if np.isinf(lam):
        return np.ones_like(np.asarray(p_hat, float))
    return np.minimum(1.0, np.maximum(C_MIN, lam * np.sqrt(p_hat)))


def expected_efficiency(c, match, f=F_CHECK):
    """Expected ESS per equivalent full outing if each run continues with prob. c.

    Each run costs f = 1/4 for its first leg and 1 - f more if continued. A match is
    kept with prob. c and then weighs 1/c, so E[sum w] = #matches and
    E[sum w^2] = sum over matches of 1/c. ESS ~ E[sum w]^2 / E[sum w^2].
    """
    work = f * len(c) + (1 - f) * c.sum()
    m = match.astype(bool)
    if not m.any():
        return 0.0
    return m.sum() ** 2 / (1 / c[m]).sum() / work


class Policy:
    """The frozen continuation rule: stop certain misses; otherwise a tree for p_hat
    plus lambda chosen on validation."""

    def __init__(self, pilot, validation, eps):
        self.eps = eps
        ok = ~certain_miss(pilot["slack1"], pilot["slack2"], eps)
        self.tree = Tree().fit(features(pilot)[ok], match(pilot, eps)[ok])
        vm = match(validation, eps)
        vp = self.tree.predict(features(validation))
        vcert = certain_miss(validation["slack1"], validation["slack2"], eps)
        self.candidates = list(LAMBDAS) + [np.inf]
        self.scores = []
        for lam in self.candidates:
            c = continue_prob(vp, lam)
            c[vcert] = 0.0
            self.scores.append(expected_efficiency(c, vm))
        k = int(np.argmax(self.scores))
        self.lam = self.candidates[k]
        self.score = self.scores[k]
        c = np.ones(len(vm))
        self.score_ordinary = expected_efficiency(c, vm)
        c[vcert] = 0.0
        self.score_certain_only = expected_efficiency(c, vm)

    def with_lambda(self, lam):
        """The same tree with lambda overridden (for demonstrating the weights)."""
        other = object.__new__(Policy)
        other.__dict__.update(self.__dict__)
        other.lam = lam
        return other

    def p_hat(self, beta, slack1, align1, slack2):
        return float(self.tree.predict([[beta, slack1, align1, slack2]])[0])

    def c(self, p_hat, certain=False):
        return 0.0 if certain else float(continue_prob(p_hat, self.lam))


# ---------------------------------------------------------------------------
# The interactive sampler
# ---------------------------------------------------------------------------

class LazyABC:
    """Lazy ABC, one outing at a time: start() runs to the checkpoint, decide()
    stops it, or flips the continuation coin and, if it says continue, finishes it.

    policy=None gives ordinary ABC (c = 1).
    """

    KEEP_PATHS = 40

    def __init__(self, eps, policy=None, seed=1, fixes=OBS_FIXES):
        self.eps, self.policy, self.seed, self.fixes = eps, policy, seed, fixes
        self.rows = {k: [] for k in ("beta", "slack1", "align1", "slack2", "certain", "p_hat",
                                     "c", "continued", "d1", "d2", "match", "w")}
        self.paths = []               # (path array, row index) of recent runs
        self.current = None           # the paused run, if any
        self.remainders = 0           # outings simulated past the checkpoint
        self._arr = None
        self.last = None

    @property
    def n_starts(self):
        return len(self.rows["beta"]) + (self.current is not None)

    def start(self):
        if self.current is not None:
            return self.current
        i = len(self.rows["beta"])
        rng = np.random.default_rng([self.seed, i, 0])
        beta = rng.uniform(0, BETA_MAX)
        path = [(0.0, 0.0, 0.0)]
        state = run_segment(rng, START, T_CHECK, beta, path)
        slack1, align1, slack2 = (float(v) for v in
                                  checkpoint_features(*state[:3], beta, self.fixes))
        certain = bool(certain_miss(slack1, slack2, self.eps))
        if self.policy is None:
            p_hat, c = np.nan, 1.0
        else:
            p_hat = 0.0 if certain else self.policy.p_hat(beta, slack1, align1, slack2)
            c = self.policy.c(p_hat, certain)
        self.current = dict(i=i, beta=beta, state=state, path=path, slack1=slack1,
                            align1=align1, slack2=slack2, certain=certain, p_hat=p_hat,
                            c=c, phase="paused")
        return self.current

    def decide(self):
        r = self.current
        if r is None:
            return None
        i = r["i"]
        go = r["c"] > 0 and np.random.default_rng([self.seed, i, 1]).random() < r["c"]
        d1 = d2 = np.nan
        m, w = False, 0.0
        if go:
            rng = np.random.default_rng([self.seed, i, 2])
            s8 = run_segment(rng, r["state"], FIX_TIMES[0], r["beta"], r["path"])
            s16 = run_segment(rng, s8, T_END, r["beta"], r["path"])
            self.remainders += 1
            d1 = distance(s8[0], s8[1], self.fixes[0])
            d2 = distance(s16[0], s16[1], self.fixes[1])
            m = max(d1, d2) < self.eps
            w = 1.0 / r["c"] if m else 0.0
        r.update(phase="done", continued=go, d1=d1, d2=d2, match=m, w=w)
        for k in self.rows:
            self.rows[k].append(r[k])
        self._arr = None
        self.paths.append((np.array(r["path"]), i))
        del self.paths[:-self.KEEP_PATHS]
        self.current = None
        self.last = r
        return r

    def run(self, n):
        if self.current is not None:
            self.decide()
        for _ in range(n):
            self.start()
            self.decide()

    def arrays(self):
        if self._arr is None:
            self._arr = {k: np.array(v, dtype=bool if k in ("continued", "match", "certain")
                                     else float)
                         for k, v in self.rows.items()}
        return self._arr

    def summary(self):
        a = self.arrays()
        n = len(a["beta"])
        stops = int((~a["continued"]).sum())
        certain_stops = int((~a["continued"] & a["certain"]).sum()) if self.policy else 0
        work = F_CHECK * (n + (self.current is not None)) + (1 - F_CHECK) * self.remainders
        w = a["w"][a["match"]]
        ess = w.sum() ** 2 / (w ** 2).sum() if len(w) else np.nan
        return dict(starts=self.n_starts, finished=n, early_stops=stops,
                    certain_stops=certain_stops, coin_stops=stops - certain_stops,
                    completed=n - stops, matches=int(a["match"].sum()), ess=ess,
                    work=work, ess_per_work=ess / work if len(w) and work else np.nan)


class Setup:
    """Everything fixed before the interactive run: the observed sheep, the pilot,
    the validation batch, the policy and the ordinary-ABC reference."""

    def __init__(self, eps=EPS):
        self.obs = observed_track()
        self.fixes = self.obs["fixes"][:, 1:]
        self.pilot = simulate_many(N_PILOT, PILOT_SEED, self.fixes)
        self.validation = simulate_many(N_VAL, VAL_SEED, self.fixes)
        self.reference = simulate_many(N_REF, REF_SEED, self.fixes)
        self.set_eps(eps)

    def set_eps(self, eps):
        self.eps = float(eps)
        self.policy = Policy(self.pilot, self.validation, self.eps)
        ref_match = match(self.reference, self.eps)
        self.ref_beta = self.reference["beta"][ref_match]
        self.ref_align1 = self.reference["align1"][ref_match]
        self.ref_rate = ref_match.mean()

    @property
    def pilot_cost(self):
        return N_PILOT + N_VAL

    def pilot_match(self):
        return match(self.pilot, self.eps)

    def pilot_certain(self):
        return certain_miss(self.pilot["slack1"], self.pilot["slack2"], self.eps)


def example_paths(lo=4.0, hi=7.0, seed=EXAMPLE_SEED, eps=EPS, fixes=OBS_FIXES):
    """Two first legs (to t = 4) at similar beta, for the 'which would you finish?'
    question. A is heading toward the first fix (alignment > 0.9, slack > -1); B is
    no farther from it (slack > -0.5) but heading away (alignment < 0). Selected for illustration: the first such pair, in
    stream order, where A goes on to match and B does not."""
    out, k = {}, 0
    while len(out) < 2:
        rng = np.random.default_rng([seed, k, 0])
        beta = rng.uniform(lo, hi)
        path = [(0.0, 0.0, 0.0)]
        state = run_segment(rng, START, T_CHECK, beta, path)
        slack1, align1, slack2 = (float(v) for v in checkpoint_features(*state[:3], beta, fixes))
        label = ("A" if slack1 > -1 and align1 > 0.9 else
                 "B" if slack1 > -0.5 and align1 < 0 else None)
        if label and label not in out:
            half = np.array(path)
            rng2 = np.random.default_rng([seed, k, 2])
            s8 = run_segment(rng2, state, FIX_TIMES[0], beta, path)
            s16 = run_segment(rng2, s8, T_END, beta, path)
            d1, d2 = distance(s8[0], s8[1], fixes[0]), distance(s16[0], s16[1], fixes[1])
            matched = max(d1, d2) < eps
            if matched == (label == "A"):
                out[label] = dict(beta=beta, state=state, half=half, full=np.array(path),
                                  slack1=slack1, align1=align1, slack2=slack2,
                                  d1=d1, d2=d2, match=matched)
        k += 1
    return out
