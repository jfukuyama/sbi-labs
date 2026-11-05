"""Interactive displays for the uniform-maximum confidence-interval notebook.

    from ci_app import Observed, Sampling, Invert, Intervals, Coverage
    obs = Observed()          # theta0, n, B, and the observed dataset
    Sampling(obs)             # draw datasets from the truth and from the fitted model
    Invert(obs)               # turn a relationship into a confidence set, one t at a time
    Intervals(obs)            # every interval for the observed dataset
    Coverage(obs)             # repeat the whole procedure on many datasets

The model and the procedures live in uniform_ci.py; this file only draws pictures
and wires up buttons. Figures are rendered to PNG and shown in an ipywidgets Image.
"""

import io

import ipywidgets as W
import numpy as np
from IPython.display import display
from matplotlib.figure import Figure

import uniform_ci as U

TRUE_C, BOOT_C, KEEP_C, EXACT_C = "#2a78d6", "#eb6834", "#1baf7a", "#8a4fbf"
DARK, GRAY, MISS_C = "#333333", "#777777", "#d1452f"
DATA_SEED, REP_SEED = 681, 2026


def _png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=90)
    return buf.getvalue()


def _button(label, cb, width="130px", style=""):
    b = W.Button(description=label, button_style=style, layout=W.Layout(width=width, height="34px"))
    b.on_click(cb)
    return b


def _clean(ax, left=False):
    for s in ("top", "right") + (() if left else ("left",)):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=8)


# ---------------------------------------------------------------------- data
class Observed:
    """True theta0, sample size n, number of bootstrap datasets B, and the observed
    data. Panels attached to it clear themselves whenever any of these change."""

    def __init__(self, theta0=10.0, n=5, B=1000, seed=DATA_SEED, show=True):
        self.seed = seed
        self.listeners = []
        st, lay = {"description_width": "150px"}, W.Layout(width="380px")
        self.w = dict(
            theta0=W.FloatSlider(value=theta0, min=1, max=50, step=0.5, description="θ₀  true value",
                                 continuous_update=False, style=st, layout=lay),
            n=W.IntSlider(value=n, min=2, max=50, description="n  sample size",
                          continuous_update=False, style=st, layout=lay),
            B=W.IntSlider(value=B, min=200, max=5000, step=100, description="B  bootstrap datasets",
                          continuous_update=False, style=st, layout=lay))
        self._busy = False
        for s in self.w.values():
            s.observe(self._changed, names="value")
        self.img = W.Image(format="png")
        self.status = W.HTML()
        self.ui = W.VBox([W.HBox([W.VBox(list(self.w.values())),
                                  W.VBox([_button("Draw a new observed dataset", self._new_data, "240px"),
                                          _button("Lecture-19 dataset", self._lecture, "240px")])]),
                          self.status, self.img])
        self.use_lecture = True
        self.regenerate()
        if show:
            display(self.ui)

    @property
    def theta0(self):
        return self.w["theta0"].value

    @property
    def n(self):
        return self.w["n"].value

    @property
    def B(self):
        return self.w["B"].value

    def _changed(self, _):
        if not self._busy:
            self.regenerate()

    def _new_data(self, _):
        self.use_lecture = False
        self.seed += 1
        self.regenerate()

    def _lecture(self, _):
        self.use_lecture = True
        self._busy = True
        self.w["theta0"].value, self.w["n"].value = 10.0, len(U.LECTURE_DATA)
        self._busy = False
        self.regenerate()

    def regenerate(self):
        lecture = self.use_lecture and self.n == len(U.LECTURE_DATA) and self.theta0 == 10
        self.x = U.LECTURE_DATA.copy() if lecture else U.simulate(np.random.default_rng(self.seed),
                                                                    self.theta0, self.n)
        self.th = U.estimate(self.x)
        rng = np.random.default_rng(self.seed + 7)
        self.se = U.se_hat(self.th, self.n, rng)              # ŝe(x), used by the bootstrap t
        self.iv = {k: (lo[0], hi[0]) for k, (lo, hi) in U.intervals(self.x, self.theta0, rng, self.B).items()}
        self.status.value = ("Lecture-19 dataset." if lecture else
                             f"Simulated from Uniform[0, θ₀] (data seed {self.seed}).") + \
            f"  θ̂(x) = max = <b>{self.th:.2f}</b>,  true θ₀ = {self.theta0:g}."
        self.render()
        for f in self.listeners:
            f()

    def render(self):
        fig = Figure(figsize=(10, 1.5), layout="constrained")
        ax = fig.add_subplot()
        hi = 1.08 * max(self.theta0, self.th)
        ax.plot(self.x, np.zeros_like(self.x), "o", color=DARK, ms=7)
        ax.axvline(self.th, color=BOOT_C, lw=2)
        ax.axvline(self.theta0, color=TRUE_C, lw=2, ls="--")
        ax.text(self.th, 0.9, f" θ̂(x) = {self.th:.2f}", color=BOOT_C, fontsize=9, ha="right" if self.th > self.theta0 else "left",
                transform=ax.get_xaxis_transform())
        ax.text(self.theta0, 0.9, f" θ₀ = {self.theta0:g} ", color=TRUE_C, fontsize=9,
                ha="left" if self.th > self.theta0 else "right", transform=ax.get_xaxis_transform())
        ax.set_xlim(0, hi)
        ax.set_yticks([])
        ax.set_title(f"Observed data: n = {self.n} draws from Uniform[0, θ₀]", fontsize=10, loc="left")
        _clean(ax)
        self.img.value = _png(fig)


# ---------------------------------------------------------------------- truth vs bootstrap
SCALES = {
    "θ̂  (raw estimates)": "raw",
    "θ̂ − θ  (difference)": "difference",
    "θ̂ / θ  (ratio)": "ratio",
}


class Sampling:
    """Draw datasets one at a time from the truth, Uniform[0, θ₀], and from the fitted
    model, Uniform[0, θ̂(x)], and overlay the histograms of their maxima."""

    def __init__(self, obs, show=True):
        self.obs = obs
        obs.listeners.append(self.reset)
        self.scale = W.ToggleButtons(options=list(SCALES), description="plot",
                                     style={"button_width": "170px"})
        self.scale.observe(lambda _: self.render(), names="value")
        self.img = W.Image(format="png", layout=W.Layout(max_width="100%", height="auto"))
        self.status = W.HTML()
        b = [_button("+1 from truth", lambda _: self.add("truth", 1), "140px"),
             _button("+1 bootstrap", lambda _: self.add("boot", 1), "140px")]
        b += [_button(f"+{k} each", (lambda k: lambda _: self.add_each(k))(k), "110px") for k in (10, 100, 1000)]
        self.ui = W.VBox([W.HBox(b + [_button("Clear", self.reset, "80px")]), self.scale, self.status, self.img])
        self.reset()
        if show:
            display(self.ui)

    def gen(self, kind):
        return self.obs.theta0 if kind == "truth" else self.obs.th

    def reset(self, _=None):
        self.rng = {"truth": np.random.default_rng(REP_SEED), "boot": np.random.default_rng(REP_SEED + 1)}
        self.draws = {"truth": [], "boot": []}
        self.last = {"truth": None, "boot": None}
        self.render()

    def add(self, kind, k):
        X = U.simulate(self.rng[kind], self.gen(kind), self.obs.n, k)
        self.draws[kind].extend(U.estimate(X))
        self.last[kind] = X[-1]
        self.render()

    def add_each(self, k):
        for kind in ("truth", "boot"):
            X = U.simulate(self.rng[kind], self.gen(kind), self.obs.n, k)
            self.draws[kind].extend(U.estimate(X))
            self.last[kind] = X[-1]
        self.render()

    def transform(self, kind, th):
        th, g = np.asarray(th), self.gen(kind)
        s = SCALES[self.scale.value]
        return th if s == "raw" else (th - g if s == "difference" else th / g)

    def render(self):
        fig = Figure(figsize=(13, 7.8), layout="constrained")
        gs = fig.add_gridspec(3, 2, height_ratios=[1.3, 2.3, 2.3], width_ratios=[3, 1.25])
        self.draw_strips(fig.add_subplot(gs[0, 0]))
        ax_t = fig.add_subplot(gs[1, 0])
        ax_b = fig.add_subplot(gs[2, 0], sharex=ax_t)
        self.draw_hist(ax_t, "truth")
        self.draw_hist(ax_b, "boot")
        fig.add_subplot(gs[0, 1]).axis("off")
        self.draw_qq(fig.add_subplot(gs[1:, 1]))
        self.img.value = _png(fig)
        self.status.value = "<span style='font-size:90%'>Dashed line = newest draw. Bar heights are counts.</span>"

    def draw_strips(self, ax):
        o = self.obs
        rows = [("observed data", o.x, DARK, None),
                ("newest from truth  Uniform[0, θ₀]", self.last["truth"], TRUE_C, o.theta0),
                ("newest bootstrap  Uniform[0, θ̂(x)]", self.last["boot"], BOOT_C, o.th)]
        for i, (lab, X, col, g) in enumerate(rows):
            y = 2 - i
            ax.text(0, y + 0.32, lab, fontsize=8, color=col)
            if g is not None:
                ax.plot([0, g], [y, y], color=col, lw=4, alpha=0.18, solid_capstyle="butt")
            if X is not None:
                ax.plot(X, np.full_like(X, y), "o", color=col, ms=6)
                m = X.max()
                ax.plot([m, m], [y - 0.3, y + 0.3], color=col, lw=2)
        ax.axvline(o.theta0, color=TRUE_C, ls="--", lw=1)
        ax.axvline(o.th, color=BOOT_C, lw=1)
        ax.set_xlim(0, 1.05 * max(o.theta0, o.th))
        ax.set_ylim(-0.5, 2.7)
        ax.set_yticks([])
        ax.set_title("Each dataset (shaded bar = the interval it is drawn from; tick = its maximum)",
                     fontsize=9, loc="left")
        _clean(ax)

    def xrange(self):
        o, s = self.obs, SCALES[self.scale.value]
        q0 = 0.0005 ** (1 / o.n)                   # 0.05% quantile of max of n Uniform[0, 1]
        big, small = max(o.theta0, o.th), min(o.theta0, o.th)
        return {"raw": (q0 * small, 1.03 * big), "difference": ((q0 - 1) * big, 0.03 * big),
                "ratio": (q0, 1.03)}[s]

    def axis_label(self, kind):
        return {"raw": {"truth": "θ̂_new", "boot": "θ̂*"},
                "difference": {"truth": "θ̂_new − θ₀", "boot": "θ̂* − θ̂(x)"},
                "ratio": {"truth": "θ̂_new / θ₀", "boot": "θ̂* / θ̂(x)"}}[SCALES[self.scale.value]][kind]

    def draw_qq(self, ax):
        """Quantiles of the bootstrap draws against quantiles of the truth draws, on the
        current scale. Points on the diagonal = the two histograms have the same distribution."""
        vt = self.transform("truth", self.draws["truth"])
        vb = self.transform("boot", self.draws["boot"])
        lo, hi = self.xrange()
        ax.plot([lo, hi], [lo, hi], color=GRAY, lw=1, ls="--")
        m = min(len(vt), len(vb), 200)
        if m >= 2:
            p = (np.arange(m) + 0.5) / m
            ax.plot(np.quantile(vt, p), np.quantile(vb, p), "o", color=DARK, ms=3.5, alpha=0.8)
        else:
            ax.text(0.5, 0.5, "Needs at least 2 draws\nfrom each scheme", transform=ax.transAxes,
                    ha="center", va="center", color=GRAY, fontsize=9)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(f"truth quantiles:  {self.axis_label('truth')}", fontsize=9, color=TRUE_C)
        ax.set_ylabel(f"bootstrap quantiles:  {self.axis_label('boot')}", fontsize=9, color=BOOT_C)
        ax.set_title("QQ plot  (dashed line: same distribution)", fontsize=9.5, loc="left")
        ax.tick_params(labelsize=8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    def draw_hist(self, ax, kind):
        o = self.obs
        s = SCALES[self.scale.value]
        lo, hi = self.xrange()
        edges = np.linspace(lo, hi, 61)
        col = TRUE_C if kind == "truth" else BOOT_C
        v = self.transform(kind, self.draws[kind])
        head = {"truth": "Truth: θ̂ of new datasets from Uniform[0, θ₀]",
                "boot": "Bootstrap: θ̂* of datasets from Uniform[0, θ̂(x)]"}[kind]
        ax.set_title(f"{head}   ({len(v)} draw{'' if len(v) == 1 else 's'})", fontsize=9.5, loc="left", color=col)
        counts = np.histogram(v, edges)[0] if len(v) else np.zeros(1)
        if len(v):
            ax.hist(v, edges, color=col, alpha=0.45)
            ax.hist(v, edges, histtype="step", color=col, lw=1)
            ax.axvline(v[-1], color=col, ls="--", lw=1.2)
        else:
            ax.text(0.5, 0.5, f"Press {'+1 from truth' if kind == 'truth' else '+1 bootstrap'}",
                    transform=ax.transAxes, ha="center", color=GRAY)
        top = 5                                    # y limit grows in 1-2-5 steps, so bars rarely rescale
        while top < 1.1 * counts.max():
            top = top * 2 if str(top)[0] in "15" else top * 5 // 2
        ax.set_ylim(0, top)
        ax.set_ylabel("count", fontsize=8)
        if s == "raw":
            ax.axvline(o.theta0, color=TRUE_C, lw=1)
            ax.text(o.theta0, 1.0, " θ₀", color=TRUE_C, fontsize=8, va="top", transform=ax.get_xaxis_transform())
            if kind == "boot":                     # θ̂(x) only matters for the bootstrap panel
                ax.axvline(o.th, color=BOOT_C, lw=1)
                ax.text(o.th, 1.0, "θ̂(x) ", color=BOOT_C, fontsize=8, va="top", ha="right",
                        transform=ax.get_xaxis_transform())
            xl = self.axis_label(kind) + "  (maximum of the dataset)"
        elif s == "difference":
            ax.axvline(0, color=GRAY, lw=0.8)
            xl = self.axis_label(kind)
        else:
            ax.axvline(1, color=GRAY, lw=0.8)
            xl = self.axis_label(kind)
        ax.set_xlim(lo, hi)
        ax.tick_params(labelbottom=True)
        ax.set_xlabel(xl, fontsize=9, color=col)
        _clean(ax, left=True)


# ---------------------------------------------------------------------- inversion
RELS = {"difference": "difference:  r = θ̂ − t",
        "ratio": "ratio:  r = θ̂ / t",
        "t": "bootstrap t:  r = (θ̂ − t) / ŝe"}
SOURCES = {"bootstrap: simulate at θ̂(x)": "fit", "oracle: simulate at θ₀": "truth"}


class Invert:
    """Pick a relationship r(θ̂, t), learn the middle 95% [a, b] of its distribution by
    simulation, then test candidate values t one at a time: keep t when the
    observed r(θ̂(x), t) lies in [a, b]."""

    def __init__(self, obs, rel="ratio", show=True):
        self.obs = obs
        obs.listeners.append(self.reset)
        st = {"description_width": "90px"}
        self.rel = W.Dropdown(options=[(v, k) for k, v in RELS.items()], value=rel,
                              description="relationship", style=st, layout=W.Layout(width="360px"))
        self.src = W.Dropdown(options=list(SOURCES), description="simulate", style=st,
                              layout=W.Layout(width="360px"))
        self.t = W.FloatSlider(description="candidate t", continuous_update=False, readout_format=".2f",
                               style=st, layout=W.Layout(width="600px"))
        self.exact = W.Checkbox(value=False, description="also simulate at every t  (purple)",
                                layout=W.Layout(width="320px"))
        for w in (self.rel, self.src):
            w.observe(lambda _: self.reset(), names="value")
        self.t.observe(self._moved, names="value")
        self.exact.observe(lambda _: self.render(), names="value")
        self.img = W.Image(format="png")
        self.status = W.HTML()
        self.ui = W.VBox([W.HBox([self.rel, self.src]), W.HBox([self.t, self.exact]),
                          self.status, self.img])
        self.reset()
        if show:
            display(self.ui)

    # -- state
    def reset(self, _=None):
        o = self.obs
        kind, at = self.rel.value, SOURCES[self.src.value]
        self.g = o.theta0 if at == "truth" else o.th
        self.R, _ = U.relationship_draws(kind, self.g, o.n, o.B, np.random.default_rng(self.BAND_SEED))
        self.a, self.b = U.band(self.R)
        self.lo, self.hi = U.invert(kind, o.th, self.a, self.b, o.se)
        his = [v[1] for v in o.iv.values()] + [self.hi, o.theta0]
        self.tmin = 0.85 * min(o.th, o.theta0)
        self.tmax = 1.1 * max(his)
        self._exact = None
        self._quiet = True
        self.t.max = max(self.tmax, self.t.max)      # widen first so min/max/value stay valid
        self.t.min = self.tmin
        self.t.max = self.tmax
        self.t.step = (self.tmax - self.tmin) / 300
        self.t.value = o.theta0
        self._quiet = False
        self.render()

    def r_obs(self, t):
        return U.relationship(self.rel.value, self.obs.th, t, self.obs.se)

    def keep(self, t):
        return self.a <= self.r_obs(t) <= self.b

    def _moved(self, _):
        if not getattr(self, "_quiet", False):
            self.render()

    BAND_SEED = REP_SEED + 5

    def band_at(self, t):
        """[a(t), b(t)]: the middle 95% of r(θ̂(X), t) when X really comes from Uniform[0, t].
        Uses the same seed and B as the band in reset(), so at t = (the generating value)
        it is exactly that band, and any difference elsewhere comes from t, not from noise."""
        o = self.obs
        R, _ = U.relationship_draws(self.rel.value, t, o.n, o.B, np.random.default_rng(self.BAND_SEED))
        return U.band(R)

    def kept_exact(self, t):
        a, b = self.band_at(t)
        return a <= self.r_obs(t) <= b

    def exact_bands(self):
        """a(t), b(t) on a grid of t, and the kept set {t : a(t) <= r(θ̂(x), t) <= b(t)}
        as a list of (lower, upper) pieces, with each end located by bisection."""
        if self._exact is None:
            ts = np.linspace(self.tmin, self.tmax, 50)
            ab = np.array([self.band_at(t) for t in ts])
            r = self.r_obs(ts)
            inside = (ab[:, 0] <= r) & (r <= ab[:, 1])

            def edge(lo, hi):                  # kept_exact changes between lo and hi
                k_lo = self.kept_exact(lo)
                for _ in range(14):
                    mid = 0.5 * (lo + hi)
                    if self.kept_exact(mid) == k_lo:
                        lo = mid
                    else:
                        hi = mid
                return 0.5 * (lo + hi)

            pieces, start = [], (ts[0] if inside[0] else None)
            for i in range(1, len(ts)):
                if inside[i] and not inside[i - 1]:
                    start = edge(ts[i - 1], ts[i])
                elif inside[i - 1] and not inside[i]:
                    pieces.append((start, edge(ts[i - 1], ts[i])))
                    start = None
            if start is not None:
                pieces.append((start, ts[-1]))
            self._exact = (ts, ab, pieces)
        return self._exact

    # -- picture
    def render(self):
        o, kind = self.obs, self.rel.value
        col = TRUE_C if SOURCES[self.src.value] == "truth" else BOOT_C
        gname = "θ₀" if SOURCES[self.src.value] == "truth" else "θ̂(x)"
        t = self.t.value
        ts = np.linspace(self.tmin, self.tmax, 400)
        r = self.r_obs(ts)

        fig = Figure(figsize=(10.5, 6.4), layout="constrained")
        gs = fig.add_gridspec(2, 2, width_ratios=[1.2, 5], height_ratios=[1.4, 4.2])
        ax = fig.add_subplot(gs[1, 1])                  # relationship (bottom)
        axh = fig.add_subplot(gs[1, 0], sharey=ax)      # simulated r (bottom left)
        axl = fig.add_subplot(gs[0, 1], sharex=ax)      # candidate values t (top)

        # y range: the curve over the t range plus the bulk of the simulated R
        rlo, rhi = np.quantile(self.R, [0.003, 1.0])
        ylo, yhi = min(r.min(), rlo), max(r.max(), rhi)
        pad = 0.06 * (yhi - ylo)
        ylo, yhi = ylo - pad, yhi + pad

        # left: distribution of R from the simulation
        edges = np.linspace(ylo, yhi, 70)
        axh.hist(self.R, edges, orientation="horizontal", color=col, alpha=0.45)
        axh.invert_xaxis()
        axh.axhspan(self.a, self.b, color=col, alpha=0.12)
        for v in (self.a, self.b):
            axh.axhline(v, color=col, lw=1)
        axh.set_xticks([])
        axh.set_title(f"r(θ̂*, {gname})\nsimulated at {gname}", fontsize=8.5, color=col)
        axh.tick_params(labelsize=8)
        for s in ("top", "left", "bottom"):
            axh.spines[s].set_visible(False)

        # main: the observed relationship as a function of the candidate t
        ax.axhspan(self.a, self.b, color=col, alpha=0.12)
        for v, lab in ((self.a, "a"), (self.b, "b")):
            ax.axhline(v, color=col, lw=1)
            ax.text(self.tmax, v, f" {lab} = {v:.3f}", color=col, fontsize=8, va="center")
        ax.plot(ts, r, color=DARK, lw=1.3, label="r(θ̂(x), t)  as a function of t")
        inside = (self.a <= r) & (r <= self.b)
        ax.plot(np.where(inside, ts, np.nan), np.where(inside, r, np.nan), color=KEEP_C, lw=4, alpha=0.8)
        if self.exact.value:
            ets, ab, _ = self.exact_bands()
            ax.plot(ets, ab[:, 0], color=EXACT_C, ls="--", lw=1.3, label="a(t), b(t): simulated at each t")
            ax.plot(ets, ab[:, 1], color=EXACT_C, ls="--", lw=1.3)
        rt = self.r_obs(t)
        k = self.keep(t)
        c = KEEP_C if k else MISS_C
        ax.plot([t], [rt], "o", color=c, ms=9, zorder=5)
        ax.plot([self.tmin, t], [rt, rt], color=c, ls=":", lw=1.2)
        axh.axhline(rt, color=c, ls=":", lw=1.5)
        ax.axvline(t, color=c, ls=":", lw=1.2)
        ax.set_ylim(ylo, yhi)
        ax.set_ylabel(f"r(θ̂(x), t)    [{RELS[kind].split(':  ')[1]}]", fontsize=9)
        ax.legend(fontsize=8, frameon=False, loc="upper right")
        fig.suptitle(f"Keep every t whose observed relationship falls in the band [a, b] learned at {gname}",
                     fontsize=10, x=0.01, ha="left")
        ax.set_xlabel("candidate value t for θ", fontsize=9)
        _clean(ax, left=True)

        # top: the candidate values on a number line
        y1, y2 = 0.68, 0.22
        axl.plot([self.lo, self.hi], [y1, y1], color=KEEP_C, lw=7, alpha=0.6, solid_capstyle="butt")
        axl.text(self.tmin, y1 + 0.2, f"kept: [{self.lo:.2f}, {self.hi:.2f}]", fontsize=8, color=KEEP_C)
        axl.plot([t], [y1], "o", color=c, ms=10, mec="white", mew=1.5, zorder=5)
        axl.axvline(t, color=c, ls=":", lw=1.2)       # continues the t line from the plot below
        if self.exact.value:
            _, _, pieces = self.exact_bands()
            for lo, hi in pieces:
                axl.plot([lo, hi], [y2, y2], color=EXACT_C, lw=7, alpha=0.6, solid_capstyle="butt")
            if pieces:
                txt = " ∪ ".join(f"[{lo:.2f}, {hi:.2f}]" for lo, hi in pieces)
                axl.text(self.tmin, y2 + 0.2, f"kept when simulating at each t: {txt}", fontsize=8, color=EXACT_C)
        axl.axvline(o.theta0, color=TRUE_C, ls="--", lw=1.2)
        axl.axvline(o.th, color=BOOT_C, lw=1.2)
        axl.text(o.theta0, 1.02, " θ₀", color=TRUE_C, fontsize=8, transform=axl.get_xaxis_transform())
        axl.text(o.th, 1.02, "θ̂(x) ", color=BOOT_C, fontsize=8, ha="right", transform=axl.get_xaxis_transform())
        axl.set_ylim(0, 1)
        axl.set_yticks([])
        axl.set_xlim(self.tmin, self.tmax)
        axl.tick_params(labelbottom=True)
        _clean(axl)
        fig.add_subplot(gs[0, 0]).axis("off")
        self.img.value = _png(fig)
        self.status.value = self.status_text(t, rt, k)

    def status_text(self, t, rt, k):
        o, kind = self.obs, self.rel.value
        f = {"difference": f"θ̂(x) − t = {o.th:.2f} − {t:.2f}",
             "ratio": f"θ̂(x) / t = {o.th:.2f} / {t:.2f}",
             "t": f"(θ̂(x) − t) / ŝe(x) = ({o.th:.2f} − {t:.2f}) / {o.se:.3f}"}[kind]
        verdict = ("<b style='color:%s'>inside [a, b]: keep t</b>" % KEEP_C if k
                   else "<b style='color:%s'>outside [a, b]: drop t</b>" % MISS_C)
        return (f"<span style='font-size:95%'>t = {t:.2f}:&nbsp; r = {f} = <b>{rt:.3f}</b>, "
                f"&nbsp;[a, b] = [{self.a:.3f}, {self.b:.3f}] &nbsp;→&nbsp; {verdict}</span>")


# ---------------------------------------------------------------------- all intervals for one dataset
class Intervals:
    """All six intervals for the observed dataset, one row each."""

    def __init__(self, obs, show=True):
        self.obs = obs
        obs.listeners.append(self.render)
        self.img = W.Image(format="png")
        self.render()
        if show:
            display(self.img)

    def render(self):
        o = self.obs
        keys = list(U.METHODS)
        fig = Figure(figsize=(10, 2.9), layout="constrained")
        ax = fig.add_subplot()
        for i, k in enumerate(keys):
            lo, hi = o.iv[k]
            y = len(keys) - 1 - i
            col = TRUE_C if U.METHODS[k]["at"] == "truth" else BOOT_C
            ax.plot([lo, hi], [y, y], color=col, lw=5, solid_capstyle="butt", alpha=0.75)
            ax.text(hi, y, f"  [{lo:.2f}, {hi:.2f}]", va="center", fontsize=8, color=DARK)
        ax.axvline(o.theta0, color=TRUE_C, ls="--", lw=1.2)
        ax.axvline(o.th, color=BOOT_C, lw=1.2)
        ax.set_yticks(range(len(keys)))
        ax.set_yticklabels([U.METHODS[k]["label"] for k in reversed(keys)], fontsize=9)
        his = [v[1] for v in o.iv.values()]
        ax.set_xlim(0.85 * min(min(v[0] for v in o.iv.values()), o.theta0), 1.18 * max(his))
        ax.set_title(f"95% intervals for the observed data (θ̂(x) = {o.th:.2f}, orange line; θ₀ = {o.theta0:g}, "
                     f"dashed blue)", fontsize=10, loc="left")
        _clean(ax, left=True)
        self.img.value = _png(fig)


# ---------------------------------------------------------------------- coverage
class Coverage:
    """Repeat everything on fresh datasets from Uniform[0, θ₀] and record how often
    each procedure's interval contains θ₀."""

    SHOW = 40

    def __init__(self, obs, show=True):
        self.obs = obs
        obs.listeners.append(self.reset)
        b = [_button(f"+{k} dataset{'s' if k > 1 else ''}", (lambda k: lambda _: self.add(k))(k), "130px")
             for k in (1, 10, 100, 500)]
        self.img = W.Image(format="png")
        self.status = W.HTML()
        self.ui = W.VBox([W.HBox(b + [_button("Clear", self.reset, "80px")]), self.status, self.img])
        self.reset()
        if show:
            display(self.ui)

    def reset(self, _=None):
        self.rng = np.random.default_rng(REP_SEED + 11)
        self.lo = {k: np.empty(0) for k in U.METHODS}
        self.hi = {k: np.empty(0) for k in U.METHODS}
        self.render()

    def add(self, k):
        o = self.obs
        X = U.simulate(self.rng, o.theta0, o.n, k)
        iv = U.intervals(X, o.theta0, self.rng, o.B)
        for m, (lo, hi) in iv.items():
            self.lo[m] = np.append(self.lo[m], lo)
            self.hi[m] = np.append(self.hi[m], hi)
        self.render()

    def render(self):
        o = self.obs
        keys = list(U.METHODS)
        K = len(self.lo[keys[0]])
        fig = Figure(figsize=(10.5, 6), layout="constrained")
        axs = fig.subplots(2, 3, sharex=True, sharey=True)
        s = slice(max(0, K - self.SHOW), K)
        if K:
            allv = np.concatenate([np.r_[self.lo[m][s], self.hi[m][s]] for m in keys])
            xlo, xhi = np.quantile(allv, [0.0, 0.99])
        else:
            xlo, xhi = 0.4 * o.theta0, 2 * o.theta0
        for ax, m in zip(axs.ravel(), keys):
            lo, hi = self.lo[m], self.hi[m]
            cov = (lo <= o.theta0) & (o.theta0 <= hi)
            for j, i in enumerate(range(s.start, K)):
                ax.plot([lo[i], hi[i]], [j, j], color=TRUE_C if cov[i] else MISS_C, lw=1.6)
            ax.axvline(o.theta0, color=DARK, lw=1)
            head = U.METHODS[m]["label"]
            ax.set_title(f"{head}\ncovers θ₀: {cov.mean():.1%} of {K}" if K else head, fontsize=9, loc="left",
                         color=TRUE_C if U.METHODS[m]["at"] == "truth" else BOOT_C)
            ax.set_yticks([])
            _clean(ax)
        axs[0, 0].set_xlim(min(xlo, 0.95 * o.theta0), max(xhi, 1.05 * o.theta0))
        for ax in axs[1]:
            ax.set_xlabel("interval   (blue = contains θ₀, red = misses)", fontsize=8)
        if not K:
            axs[0, 0].text(0.05, 0.5, "Press a + button", transform=axs[0, 0].transAxes, color=GRAY)
        self.img.value = _png(fig)
        self.status.value = (f"<span style='font-size:90%'>Each dataset: n = {o.n} draws from Uniform[0, {o.theta0:g}], "
                             f"B = {o.B} bootstrap datasets per interval. Newest {self.SHOW} intervals shown, "
                             f"newest at the top; the coverage counts use all {K}.</span>")
