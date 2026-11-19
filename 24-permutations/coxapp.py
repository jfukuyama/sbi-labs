"""Interactive displays for Cox's (1958) two-instrument example.

    from coxapp import Design, Experiments
    design = Design()              # SD ratio, alternative theta_1; the three tests' cutoffs
    Experiments(design)            # add draws at a chosen theta, one or 1000 at a time

A fair coin Z chooses the precise instrument (Z = 1, sd 1) or the imprecise one (Z = 0,
sd = the ratio); we measure X ~ N(theta, sd^2) once and know which instrument was used.
Test H0: theta = 0 at alpha = 0.05. The three methods of the slides:

    method 1, ignore Z      one cutoff for both instruments, size 0.05 under the mixture
    method 2, conditional   reject if X > 1.64 sd           (size 0.05 on each instrument)
    method 3, most powerful most powerful against theta_1 over the whole experiment
                            (Neyman-Pearson): size 0.05 only on average over the coin

Cox's example: ratio 10 and theta_1 = one imprecise sd. The precise instrument then detects
theta_1 almost surely even at a tiny size, so method 3 spends almost nothing
there (x > 5.08 precise sd) and lets the imprecise instrument's size rise to nearly 10%
(x > 1.28 imprecise sd): Cox's "5 sigma_2" and "1.28 sigma_1" (his population 1 is the
imprecise one).

The model and the tests live in coxmodels.py. Figures are rendered to PNG and shown in an
ipywidgets Image, as in app.py.
"""

import ipywidgets as W
import numpy as np
from IPython.display import display
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from scipy.stats import norm

import coxmodels as C
from app import _button, _png

ALPHA = 0.05
TESTS = {       # the slides' three methods, in their order
    "ignore_z": dict(label="Method 1: ignore Z", short="Method 1 (ignore Z)",
                     sub="one cutoff for both instruments", color="#b35806", ls="-."),
    "conditional": dict(label="Method 2: conditional", short="Method 2 (conditional)",
                        sub="size 0.05 on each instrument", color="#2166ac", ls="-"),
    "most_powerful": dict(label="Method 3: most powerful", short="Method 3 (most powerful)",
                          sub=None, color="#404040", ls="--"),
}
ZLAB = {C.PRECISE: "Z = 1", C.IMPRECISE: "Z = 0"}      # the slides' labels
INST_COLORS = {C.PRECISE: "#1b7837", C.IMPRECISE: "#762a83"}
LIGHT = "#d9d9d9"
NULL_COLOR = "#a6a6a6"
SEED = 1958
BULK = 1000


def _strip(ax):
    ax.set_yticks([])
    for sp in ("left", "top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=10)


# ---------------------------------------------------------------------- the design
class Design:
    """The SD ratio (imprecise / precise; the precise instrument has sd 1) and the
    alternative theta_1 that method 3 is most powerful against. Shows both null
    distributions with each method's cutoffs, one panel per method. Panels attached to it update when
    these change."""

    def __init__(self, ratio=5.0, theta1=0.25, show=True):
        self.listeners = []
        st, lay = {"description_width": "260px"}, W.Layout(width="600px")
        self.w_ratio = W.FloatSlider(value=ratio, min=1, max=10, step=0.5, continuous_update=False,
                                     description="SD ratio (imprecise / precise)", style=st,
                                     layout=lay)
        self.w_theta1 = W.FloatSlider(value=theta1, min=0.25, max=10, step=0.25,
                                      continuous_update=False,
                                      description="alternative θ₁ (for method 3)",
                                      style=st, layout=lay)
        for w in (self.w_ratio, self.w_theta1):
            w.observe(lambda _: self._changed(), names="value")
        self.b_cox = _button("Cox: ratio 10, θ₁ = 10", lambda _: self.set(10, 10), "190px")
        self.img = W.Image(format="png")
        self.ui = W.VBox([W.HBox([W.VBox([self.w_ratio, self.w_theta1]), self.b_cox],
                                 layout=W.Layout(align_items="center")),
                          self.img])
        self._quiet = False
        self.render()
        if show:
            display(self.ui)

    @property
    def setup(self):
        return C.Setup(sigma1=1.0, sigma2=float(self.w_ratio.value),
                       theta1=float(self.w_theta1.value), alpha=ALPHA)

    def cut(self, test):
        """Cutoffs on the x scale, (precise, imprecise)."""
        s = self.setup
        return C.cutoffs(s, test) * s.sigmas

    def set(self, ratio, theta1):
        self._quiet = True
        self.w_ratio.value, self.w_theta1.value = ratio, theta1
        self._quiet = False
        self._changed()

    def _changed(self):
        if self._quiet:
            return
        self.render()
        for f in self.listeners:
            f()

    def render(self):
        s = self.setup
        fig = Figure(figsize=(18, 5.2), layout="constrained")
        axes = fig.subplots(1, 3, sharey=True)
        lo = -3.2 * s.sigma2                     # extra room on the right for the labels
        hi = max(4.8 * s.sigma2, 1.12 * max(self.cut(t).max() for t in TESTS))
        for ax, t in zip(axes, TESTS):
            self.draw_test(ax, t, lo, hi)
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=2,
                   fontsize=11, frameon=False)
        self.img.value = _png(fig)

    def draw_test(self, ax, test, lo, hi):
        s, r = self.setup, TESTS[test]
        g = np.linspace(lo, hi, 1200)
        top = norm.pdf(0, 0, s.sigma1)
        cut = self.cut(test)
        for k, y_lab in ((C.PRECISE, 0.96), (C.IMPRECISE, 0.62)):
            sig, col, c = s.sigmas[k], INST_COLORS[k], cut[k]
            f = norm.pdf(g, 0, sig)
            ax.plot(g, f, color=col, lw=1.8,
                    label=f"{C.NAMES[k]} instrument ({ZLAB[k]}): N(0, {sig:g}²)")
            ax.fill_between(g, 0, f, where=g >= c, color=col, alpha=0.35, lw=0)
            ax.plot([c, c], [0, y_lab * top], color=col, lw=1.6, ls=r["ls"])
            right = c < lo + 0.7 * (hi - lo)          # label on the side with room
            ax.text(c, y_lab * top, f" {C.NAMES[k]}: reject \n if x > {c:.3g} \n"
                                    f" size {norm.sf(c / sig):.3f} ",
                    color=col, fontsize=10.5, va="top", ha="left" if right else "right")
        power = C.overall(s, C.cutoffs(s, test), s.theta1)
        sub = r["sub"] or f"chosen for the alternative θ₁ = {s.theta1:g}"
        ax.set_title(f"{r['label']}\n{sub}\npower at θ₁ = {s.theta1:g}: {power:.3f}", fontsize=11,
                     loc="left", color=r["color"], fontweight="bold")
        ax.set_xlim(lo, hi)
        ax.set_ylim(-0.03 * top, 1.1 * top)
        _strip(ax)
        ax.set_xlabel("x", fontsize=11)


# ---------------------------------------------------------------------- the experiments
class Experiments:
    """Run experiments at a chosen true theta, one at a time or in bulk: flip the coin,
    measure once. One histogram of the measurements per instrument, over the null density,
    with the measurements that the chosen test rejects highlighted. The x-axes depend only
    on the design and theta, so they stay put as draws accumulate. Changing theta or the
    design starts over."""

    def __init__(self, design, theta=0.0, bulk=BULK, show=True):
        self.design = design
        design.listeners.append(self.clear)
        self.bulk = bulk
        self.rng = np.random.default_rng(SEED)
        st = {"description_width": "60px"}
        self.w_theta = W.FloatSlider(value=theta, min=-2, max=10, step=0.25,
                                     continuous_update=False, description="true θ", style=st,
                                     layout=W.Layout(width="380px"))
        self.w_theta.observe(lambda _: self.clear(), names="value")
        self.w_test = W.ToggleButtons(options=[(r["short"], t) for t, r in TESTS.items()],
                                      value="conditional", description="highlight rejections of",
                                      style={"button_width": "190px",
                                             "description_width": "170px"})
        self.w_test.observe(lambda _: self.render(), names="value")
        self.img = W.Image(format="png")
        self.status = W.HTML()
        self.ui = W.VBox([W.HBox([self.w_theta,
                                  _button("Add 1 draw", lambda _: self.add(1), "120px", "primary"),
                                  _button(f"Add {bulk} draws", lambda _: self.add(bulk), "140px"),
                                  _button("Clear", lambda _: self.clear(), "90px")],
                                 layout=W.Layout(align_items="center")),
                          self.w_test, self.status, self.img])
        self.clear()
        if show:
            display(self.ui)

    def clear(self):
        self.i, self.x = np.zeros(0, int), np.zeros(0)
        self.render()

    def add(self, n):
        i, x = C.simulate(self.design.setup, self.w_theta.value, n, self.rng)
        self.i, self.x = np.concatenate([self.i, i]), np.concatenate([self.x, x])
        self.render()

    def extent(self, k):
        """x-range for instrument k: covers the null, the sampling distribution at theta
        (4 sd each way) and every test's cutoff. Grows only for a draw beyond it."""
        s, th = self.design.setup, self.w_theta.value
        sig = s.sigmas[k]
        cuts = [self.design.cut(t)[k] for t in TESTS]
        lo = min(-4 * sig, th - 4 * sig, min(cuts) - sig)
        hi = max(4 * sig, th + 4 * sig, max(cuts) + sig)
        x = self.x[self.i == k]
        if len(x):
            lo, hi = min(lo, x.min()), max(hi, x.max())
        return lo, hi

    def render(self):
        s, th, test = self.design.setup, self.w_theta.value, self.w_test.value
        fig = Figure(figsize=(14, 4.4))
        axes = fig.subplots(1, 2)
        fig.subplots_adjust(left=0.07, right=0.985, top=0.8, bottom=0.17, wspace=0.17)
        for k, ax in zip((C.PRECISE, C.IMPRECISE), axes):     # fixed margins: the plots don't
            self.draw_instrument(ax, k, test)                    # move as the draws accumulate
        self.img.value = _png(fig)

        n = len(self.x)
        if n == 0:
            self.status.value = (f"<div style='font-size:115%'>No draws yet (true θ = {th:g}). "
                                 f"Press <b>Add 1 draw</b> or <b>Add {self.bulk} draws</b>.</div>")
            return
        k, x = self.i[-1], self.x[-1]
        last = " &nbsp; ".join(
            f"<span style='color:{r['color']}'>{r['short']}: "
            f"<b>{'reject' if x > self.design.cut(t)[k] else 'do not reject'}</b></span>"
            for t, r in TESTS.items())
        rows = []
        for t, r in TESTS.items():
            rej = C.decide(s, self.i, self.x, t)
            exact = C.reject_prob(s, C.cutoffs(s, t), th)
            per = " &nbsp; ".join(
                f"{C.NAMES[j]} {rej[self.i == j].mean() if (self.i == j).any() else 0:.3f} "
                f"(exact {exact[j]:.3f})" for j in (C.PRECISE, C.IMPRECISE))
            rows.append(f"<tr><td style='padding:1px 10px; color:{r['color']}'><b>{r['short']}</b></td>"
                        f"<td style='padding:1px 10px'><b>overall {rej.mean():.3f}</b> "
                        f"(exact {exact.mean():.3f})</td><td style='padding:1px 10px'>{per}</td></tr>")
        what = "level (H₀ is true)" if th == 0 else f"power at θ = {th:g}"
        self.status.value = (
            f"<div style='font-size:115%'>Latest draw: <b>{C.NAMES[k]} instrument ({ZLAB[k]}), "
            f"x = {x:.2f}</b> &nbsp; {last}<br>"
            f"{n} draw{'s' if n > 1 else ''} with true θ = {th:g}. Rejection rates, i.e. the "
            f"<b>{what}</b>:<table style='margin-top:2px'>{''.join(rows)}</table></div>")

    def draw_instrument(self, ax, k, test):
        s, r = self.design.setup, TESTS[test]
        sig, col = s.sigmas[k], INST_COLORS[k]
        x = self.x[self.i == k]
        m = len(x)
        c = self.design.cut(test)[k]
        lo, hi = self.extent(k)
        w = (hi - lo) / 45                           # bins fixed by the extent, aligned at c
        edges = c + w * np.arange(np.floor((lo - c) / w), np.ceil((hi - c) / w) + 1)
        g = np.linspace(edges[0], edges[-1], 600)
        if m:
            rej = x > c
            counts, _, _ = ax.hist(x, edges, color=LIGHT, label="not rejected")
            ax.hist(x[rej], edges, color=r["color"], alpha=0.85,
                    label=f"rejected by {r['short']}")
            scale, top = m * w, counts.max()
            ax.set_ylabel("count", fontsize=11)
        else:
            rej = np.zeros(0, bool)
            scale, top = 1.0, 0                      # no counts yet: plain density
            ax.set_ylabel("null density", fontsize=11)
        f = scale * norm.pdf(g, 0, sig)
        ax.plot(g, f, color=NULL_COLOR, lw=1.8, ls="--",
                label="null N(0, σ²)" + (", scaled to the counts" if m else " density"))
        if m and self.i[-1] == k:                    # mark the latest draw
            ax.plot([self.x[-1]], [0], marker="^", ms=13, color="black", clip_on=False,
                    zorder=5, label="latest draw", ls="none")
        ax.axvline(c, color=r["color"], ls=r["ls"], lw=1.6)
        right = c < edges[0] + 0.85 * (edges[-1] - edges[0])
        ax.text(c, 0.98, f" reject if x > {c:.3g} ",
                transform=ax.get_xaxis_transform(), va="top", ha="left" if right else "right",
                fontsize=10.5, color=r["color"])
        ax.set_title(f"{C.NAMES[k].capitalize()} instrument ({ZLAB[k]}, sd {sig:g})\n{m} measurement{'' if m == 1 else 's'}, "
                     f"{rej.sum()} rejected ({rej.mean() if m else 0:.3f})",
                     fontsize=11, loc="left", color=col, fontweight="bold")
        ax.set_xlim(edges[0], edges[-1])
        ax.set_ylim(0, 1.2 * max(top, f.max(), 1 if m else 0))
        ax.set_xlabel("measured x", fontsize=11)
        if m:
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(labelsize=10)
