"""Interactive displays for the lecture-24 permutation test for independence.

    from app import Observed, PermTest, Repeat
    obs = Observed()                       # joint distribution, strength s, n, one observed dataset
    obs = Observed(data="lecture")         # the dataset from the slides (r = 0.99)
    obs = Observed(data=(x, y))            # your own data (no unconditional comparison then)
    PermTest(obs, "abs(cor(x, y))")        # the test on the observed data, statistic as an expression ...
    PermTest(obs, lambda x, y: ...)        # ... or any Python function of x and y
    Repeat(obs, "abs(cor(x, y))")          # rerun the whole experiment many times: level and power

PermTest shows two ways of simulating datasets under H0 (X independent of Y):
    permutation     hold x_obs fixed, permute y_obs   (what we can actually do)
    unconditional   new X ~ P, Y ~ Q, independently   (needs the true marginals)
and for each, the newest simulated dataset (as a pairing diagram and as a scatter
plot) and the statistic from every simulated dataset so far.

Models and statistics live in permmodels.py. Figures are rendered to PNG and shown
in an ipywidgets Image, so the app works with the ordinary inline backend.
"""

import inspect
import io
import re

import ipywidgets as W
import matplotlib
import numpy as np
from IPython.display import display
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure

import permmodels as M

OBS_COLOR = "#b2182b"
ROWS = {
    "perm": dict(label="Permutation", sub="hold x_obs, permute y_obs", color="#2166ac", offset=1),
    "uncond": dict(label="Unconditional", sub="new X ~ P, Y ~ Q, independent", color="#555555",
                   offset=2),
}
GRAY = "#888888"
DATA_SEED, REP_SEED = 2323, 681
SIZES = [5, 10, 20, 50, 100, 200]
ALPHAS = [0.01, 0.05, 0.10]
Q_MARK, Q_COLOR = 0.9, "#7b3294"     # the quantile marked on the observed data
N_EXPERIMENTS = 2000    # Repeat's default number of experiments
M_NULL = 4000           # unconditional null draws used by Repeat for its critical value


# Text size for projecting in class. Each figure is drawn on a canvas FIG_SCALE times
# smaller, at FIG_SCALE times the resolution: the PNG keeps its size in pixels, but all text
# (and lines and markers) comes out FIG_SCALE times larger relative to the plot.
FIG_SCALE = 1.5
DPI = 90


def _png(fig):
    w, h = fig.get_size_inches()
    fig.set_size_inches(w / FIG_SCALE, h / FIG_SCALE)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=DPI * FIG_SCALE)
    return buf.getvalue()


def _button(label, cb, width="130px", style=""):
    b = W.Button(description=label, button_style=style, layout=W.Layout(width=width, height="34px"))
    b.on_click(cb)
    return b


def _clean(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=8)


def _rank_colors(x):
    """One color per observation, by the rank of its x value, so a unit can be
    followed from panel to panel."""
    n = len(x)
    r = np.argsort(np.argsort(x)) / max(n - 1, 1)
    return matplotlib.colormaps["viridis"](0.05 + 0.8 * r)


def _range(*vs):
    v = np.concatenate([np.asarray(a, float) for a in vs])
    lo, hi = v.min(), v.max()
    if hi - lo < 1e-12:
        lo, hi = lo - 0.5, hi + 0.5
    pad = 0.06 * (hi - lo)
    return lo - pad, hi + pad


def draw_pairs(ax, x, y, colors, xr, yr):
    """Pairing diagram: the x values on the left axis, the y values on the right,
    a line joining the two members of each pair. Permuting y keeps every dot where
    it is and changes only the lines."""
    n = len(x)
    u, v = (x - xr[0]) / (xr[1] - xr[0]), (y - yr[0]) / (yr[1] - yr[0])
    lw, alpha, ms = (1.4, 0.85, 5) if n <= 30 else (0.7, 0.45, 3) if n <= 100 else (0.5, 0.3, 2)
    ax.add_collection(LineCollection([[(0, a), (1, b)] for a, b in zip(u, v)], colors=colors,
                                     linewidths=lw, alpha=alpha))
    ax.scatter(np.zeros(n), u, s=ms ** 2, color=colors, zorder=3, lw=0)
    ax.scatter(np.ones(n), v, s=ms ** 2, color=colors, zorder=3, lw=0)
    for pos, lab, r in ((0, "x", xr), (1, "y", yr)):
        ax.plot([pos, pos], [0, 1], color=GRAY, lw=0.8, zorder=1)
        ax.text(pos, 1.03, lab, ha="center", va="bottom", fontsize=10, style="italic")
        side, ha = (-0.06, "right") if pos == 0 else (1.06, "left")
        for val in (r[0], r[1]):
            ax.text(side, (val - r[0]) / (r[1] - r[0]), f"{val:.2g}", ha=ha, va="center",
                    fontsize=7, color=GRAY)
    ax.set_xlim(-0.45, 1.45)
    ax.set_ylim(-0.04, 1.1)
    ax.axis("off")


def draw_scatter(ax, x, y, colors, xr, yr, t=None):
    n = len(x)
    ax.scatter(x, y, s=36 if n <= 30 else 16 if n <= 100 else 9, color=colors, lw=0, alpha=0.9)
    ax.set_xlim(*xr)
    ax.set_ylim(*yr)
    if t is not None:
        ax.text(0.02, 0.97, f"T = {t:.3g}", transform=ax.transAxes, va="top", fontsize=9)
    _clean(ax)


def _label(stat):
    """Text for the statistic box: the expression itself, a lambda's body, or name(x, y)."""
    if isinstance(stat, str):
        return stat
    if getattr(stat, "label", None):
        return stat.label
    name = getattr(stat, "__name__", "")
    if name == "<lambda>":
        try:
            src = inspect.getsource(stat)
            m = re.search(r"lambda\s+x\s*,\s*y\s*:\s*(.*)", src, re.S)
            rest = m.group(1)
            depth, end = 0, len(rest)
            for i, ch in enumerate(rest):       # the body ends at a , ) or newline outside brackets
                if ch in "([{":
                    depth += 1
                elif ch in ")]}":
                    if depth == 0:
                        end = i
                        break
                    depth -= 1
                elif ch in ",\n;" and depth == 0:
                    end = i
                    break
            body = rest[:end].strip()
            if body:
                return body
        except (OSError, TypeError, AttributeError):
            pass
        return "(function passed in)"
    return f"{name}(x, y)" if name else "(function passed in)"


def _limits(obs, datasets):
    """x and y plot ranges. With a known joint distribution these are fixed for the
    current (model, n, s) and grow only to fit a dataset that falls outside them."""
    xs, ys = [d[0] for d in datasets], [d[1] for d in datasets]
    if obs.joint is not None:
        (xl, yl) = M.limits(obs.joint.name, obs.n, obs.s)
        xs, ys = xs + [np.array(xl)], ys + [np.array(yl)]
    return _range(*xs), _range(*ys)


# ---------------------------------------------------------------------- observed data
class Observed:
    """The joint distribution R, the dependence strength s, the sample size n, and
    one observed dataset (x_obs, y_obs). Panels attached to it reset when these change.

    data: None (simulate from R), "lecture" (the dataset from the slides), or (x, y)."""

    def __init__(self, s=0.0, n=10, data=None,
                 seed=DATA_SEED, show=True):
        self.seed = seed
        self.listeners = []          # f(what) with what in {"settings", "data"}
        self._quiet = False
        st, lay = {"description_width": "110px"}, W.Layout(width="380px")
        self.w_s = W.FloatSlider(value=s, min=0, max=M.JOINTS[M.MIXTURE].s_max, step=0.05,
                                 description="dependence s", continuous_update=False, style=st, layout=lay)
        self.w_n = W.SelectionSlider(options=SIZES, value=n, description="n  pairs",
                                     continuous_update=False, style=st, layout=lay)
        for w in (self.w_s, self.w_n):
            w.observe(lambda _: self._settings_changed(), names="value")
        self.note = W.HTML()
        self.img = W.Image(format="png")
        self.status = W.HTML()
        self.b_new = _button("Draw a new observed dataset", self._new_data, "240px")
        self.b_lec = _button("Use the dataset from the slides", lambda _: self.use_lecture(), "240px")
        self.ui = W.VBox([
            W.HBox([W.VBox([self.w_s, self.w_n]), self.note]),
            W.HBox([self.b_new, self.b_lec]), self.status, self.img])
        self.fixed = None            # None, "lecture" or "yours"
        if data is None:
            self.regenerate(notify=False)
        elif isinstance(data, str) and data == "lecture":
            self.use_lecture(notify=False)
        else:
            x, y = (np.asarray(v, float).ravel() for v in data)
            if len(x) != len(y) or len(x) < 3:
                raise ValueError("x and y need the same length, at least 3")
            self.x, self.y, self.fixed = x, y, "yours"
            for w in (self.w_s, self.w_n, self.b_new, self.b_lec):
                w.disabled = True
            self.render()
        if show:
            display(self.ui)

    # -- state
    @property
    def joint(self):
        """The true joint distribution, or None for data you supplied."""
        return None if self.fixed == "yours" else M.JOINTS[M.MIXTURE]

    @property
    def s(self):
        return self.w_s.value

    @property
    def n(self):
        return len(self.x)

    def _settings_changed(self):
        if self._quiet:
            return
        self.fixed = None
        self.regenerate(what="settings")

    def _new_data(self, _):
        self.seed += 1
        self.fixed = None
        self.regenerate(what="data")

    def regenerate(self, notify=True, what="data"):
        rng = np.random.default_rng(self.seed)
        self.x, self.y = self.joint.sample(rng, self.w_n.value, self.s)
        self.render()
        if notify:
            self._notify(what)

    def use_lecture(self, notify=True):
        self._quiet = True
        self.w_s.value = 0.0
        self.w_n.value = 10
        self._quiet = False
        self.x, self.y, self.fixed = M.LECTURE_X.copy(), M.LECTURE_Y.copy(), "lecture"
        self.render()
        if notify:
            self._notify("settings")

    def _notify(self, what):
        for f in self.listeners:
            f(what)

    # -- picture
    def render(self):
        j = self.joint
        self.note.value = (f"<div style='font-size:110%; color:#555; max-width:520px; margin-left:16px'>"
                           f"{j.note}<br><i>{j.strength_label}</i>; s = 0 is independence (H₀ true).</div>"
                           if j else "")
        x, y = self.x, self.y
        colors = _rank_colors(x)
        xr, yr = _limits(self, [(x, y)])
        fig = Figure(figsize=(11, 3.4), layout="constrained")
        gs = fig.add_gridspec(1, 3, width_ratios=[0.8, 1.6, 0.45])
        ap, asc, atxt = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])
        atxt.axis("off")
        draw_pairs(ap, x, y, colors, xr, yr)
        ap.set_title("Pairs", fontsize=11, loc="left", pad=14)
        draw_scatter(asc, x, y, colors, xr, yr)
        asc.set_xlabel("x", fontsize=9), asc.set_ylabel("y", fontsize=9)
        if j is not None:
            self.draw_quantiles(ap, asc, atxt, xr, yr)
        asc.set_title(f"Observed data: n = {len(x)},  r = {M.cor(x, y):.3f}", fontsize=11, loc="left")
        self.img.value = _png(fig)
        src = {"lecture": "the dataset from the slides (unusual observations, n = 10)",
               "yours": "your data (the true joint distribution is unknown)"}.get(
            self.fixed, f"simulated from {j.name if j else ''} with s = {self.s:g}; data seed {self.seed}")
        self.status.value = (f"<span style='font-size:115%'>Observed: {src}. Color = rank of x, "
                             f"so you can follow each pair across panels.</span>")


    def draw_quantiles(self, ap, asc, atxt, xr, yr, p=Q_MARK):
        """Mark the p quantiles of the true marginals P and Q, and count the points beyond them."""
        qx, qy = M.marginal_quantiles(self.joint.name, self.s, p)
        x, y = self.x, self.y
        kw = dict(color=Q_COLOR, lw=1.1, ls="--", zorder=0)
        asc.axvline(qx, **kw)
        asc.axhline(qy, **kw)
        asc.text(qx, yr[0], f" x = {qx:.3g}", fontsize=8, color=Q_COLOR, va="bottom")
        asc.text(xr[0], qy, f" y = {qy:.3g}", fontsize=8, color=Q_COLOR, va="bottom")
        for pos, q, r in ((0, qx, xr), (1, qy, yr)):        # ticks on the pairing diagram
            u = (q - r[0]) / (r[1] - r[0])
            ap.plot([pos - 0.07, pos + 0.07], [u, u], color=Q_COLOR, lw=2, zorder=4)
        atxt.text(0.0, 1.0,
                  f"# x above {p:g} quantile = {int(np.sum(x > qx))}\n"
                  f"# y above {p:g} quantile = {int(np.sum(y > qy))}",
                  transform=atxt.transAxes, ha="left", va="top", fontsize=10, color=Q_COLOR,
                  linespacing=1.6)


# ---------------------------------------------------------------------- statistic box
class _StatisticBox:
    """A preset dropdown plus a text box for the statistic T(x, y)."""

    def __init__(self, statistic, namespace, on_change):
        self.namespace, self.on_change = namespace, on_change
        label = _label(statistic)
        presets = {v: k for k, v in M.STATISTICS.items()}
        self.dd = W.Dropdown(options=["(custom)"] + list(M.STATISTICS),
                             value=presets.get(label, "(custom)"), layout=W.Layout(width="290px"))
        self.text = W.Text(value=label, description="T(x, y) =", continuous_update=False,
                           layout=W.Layout(width="440px"), style={"description_width": "65px"})
        self.dd.observe(self._preset, names="value")
        self.text.observe(self._typed, names="value")
        self.T = M.make_statistic(statistic, namespace) if isinstance(statistic, str) else statistic
        self.ui = W.VBox([W.HBox([self.text, self.dd]),
                          W.HTML("<span style='font-size:105%; color:#666'>an expression in <code>x</code> "
                                 "and <code>y</code> (numpy arrays); press Enter. Available: <code>np</code>, "
                                 "<code>stats</code>, <code>cor</code>, <code>spearman</code>, "
                                 "<code>dcor</code>, and your notebook's variables. Large T should be "
                                 "evidence against independence.</span>")])
        self.error = None

    def _preset(self, ch):
        if ch["new"] != "(custom)":
            self.text.value = M.STATISTICS[ch["new"]]

    def _typed(self, ch):
        try:
            self.T = M.make_statistic(ch["new"], self.namespace)
            self.error = None
        except (SyntaxError, NameError) as e:
            self.error = f"Couldn't read that expression: {e}"
        presets = {v: k for k, v in M.STATISTICS.items()}
        self.dd.value = presets.get(ch["new"], "(custom)")
        self.on_change()

    def __call__(self, x, y):
        v = np.asarray(self.T(x, y), float)
        if v.size != 1:
            raise ValueError(f"T(x, y) should return one number; it returned shape {v.shape}")
        return float(v)

    @property
    def label(self):
        return self.text.value


# ---------------------------------------------------------------------- the test on the observed data
class PermTest:
    """Simulate datasets under H0 two ways (permuting y_obs, and, when the true
    distribution is known, drawing fresh X ~ P and Y ~ Q) and accumulate T."""

    def __init__(self, obs, statistic="abs(cor(x, y))", alpha=0.05, show=True):
        self.obs = obs
        obs.listeners.append(lambda what: self.reset())
        self.stat = _StatisticBox(statistic, inspect.stack()[1].frame.f_globals, self.reset)
        self.w_alpha = W.Dropdown(options=ALPHAS, value=alpha, description="α",
                                  layout=W.Layout(width="130px"), style={"description_width": "20px"})
        self.w_alpha.observe(lambda _: self.render(), names="value")
        groups = []
        for kind, r in ROWS.items():
            lab = W.HTML(f"<b style='color:{r['color']}'>{r['label']}</b> "
                         f"<span style='font-size:105%; color:#666'>{r['sub']}</span>")
            bs = [_button(f"+{k}", (lambda kind, k: lambda _: self.add(k, kind))(kind, k), "70px")
                  for k in (1, 100, 1000)]
            groups.append(W.VBox([lab, W.HBox(bs)], layout=W.Layout(margin="0 28px 0 0")))
        self.img = W.Image(format="png")
        self.status = W.HTML()
        self.ui = W.VBox([self.stat.ui,
                          W.HBox(groups + [W.VBox([W.HTML("&nbsp;"), W.HBox([
                              _button("Clear", self.reset, "80px"), self.w_alpha])])]),
                          self.status, self.img])
        self.reset()
        if show:
            display(self.ui)

    def available(self, kind):
        return kind == "perm" or self.obs.joint is not None

    def reset(self, _=None):
        self.rng = {k: np.random.default_rng(REP_SEED + r["offset"]) for k, r in ROWS.items()}
        self.draws = {k: [] for k in ROWS}
        self.newest = {k: None for k in ROWS}
        self.error = self.stat.error
        self.t_obs = None
        if not self.error:
            try:
                self.t_obs = self.stat(self.obs.x, self.obs.y)
            except Exception as e:                   # noqa: BLE001 -- show any statistic error
                self.error = f"{type(e).__name__}: {e}"
        self.render()

    def simulate(self, kind):
        o, rng = self.obs, self.rng[kind]
        if kind == "perm":
            return o.x, rng.permutation(o.y)
        return M.sample_null(o.joint, rng, o.n, o.s)

    def add(self, k, kind):
        if self.error or not self.available(kind):
            return
        try:
            for _ in range(k):
                d = self.simulate(kind)
                self.draws[kind].append(self.stat(*d))
            self.newest[kind] = d
        except Exception as e:                       # noqa: BLE001
            self.error = f"{type(e).__name__}: {e}"
        self.render()

    def summary(self, kind):
        t = np.asarray(self.draws[kind])
        if len(t) == 0 or self.t_obs is None:
            return None
        a = self.w_alpha.value
        c = float(np.quantile(t, 1 - a))
        return dict(n=len(t), c=c, p=float(np.mean(t >= self.t_obs)), reject=self.t_obs > c)

    # -- picture
    def render(self):
        o = self.obs
        fig = Figure(figsize=(16, 9.2), layout="constrained")
        gs = fig.add_gridspec(3, 3, width_ratios=[0.75, 1, 1.9])
        datasets = [(o.x, o.y)] + [self.newest[k] for k in ROWS if self.newest[k] is not None]
        xr, yr = _limits(o, datasets)
        edges = self.bins()
        obs_colors = _rank_colors(o.x)

        # row 0: observed
        ap, asc, acmp = (fig.add_subplot(gs[0, i]) for i in range(3))
        draw_pairs(ap, o.x, o.y, obs_colors, xr, yr)
        ap.set_title("Pairs", fontsize=10.5, loc="left", pad=14)
        ap.text(-0.45, 0.5, "Observed", rotation=90, va="center", ha="center", fontsize=11,
                fontweight="bold", color=OBS_COLOR, transform=ap.transData)
        draw_scatter(asc, o.x, o.y, obs_colors, xr, yr, self.t_obs)
        asc.set_title("Scatter plot", fontsize=10.5, loc="left")
        self.draw_compare(acmp, edges)

        # rows 1, 2: the two null simulations
        ax_h = []
        for i, (kind, r) in enumerate(ROWS.items(), start=1):
            ap, asc = fig.add_subplot(gs[i, 0]), fig.add_subplot(gs[i, 1])
            ah = fig.add_subplot(gs[i, 2], sharex=ax_h[0] if ax_h else None)
            ax_h.append(ah)
            ap.text(-0.45, 0.5, r["label"], rotation=90, va="center", ha="center", fontsize=11,
                    fontweight="bold", color=r["color"], transform=ap.transData)
            d = self.newest[kind]
            if d is None:
                ap.set_xlim(-0.45, 1.45), ap.axis("off")
                msg = "newest simulated dataset\nappears here" if self.available(kind) else \
                    "not available:\nthe true joint\ndistribution is unknown"
                asc.text(0.5, 0.5, msg, transform=asc.transAxes, ha="center", va="center",
                         color=GRAY, fontsize=9)
                asc.set_xticks([]), asc.set_yticks([])
                _clean(asc)
            else:
                cols = obs_colors if kind == "perm" else _rank_colors(d[0])
                draw_pairs(ap, d[0], d[1], cols, xr, yr)
                draw_scatter(asc, d[0], d[1], cols, xr, yr, self.draws[kind][-1])
            self.draw_hist(ah, kind, edges)
        ax_h[-1].set_xlabel(f"T(x, y) = {self.stat.label}", fontsize=9)
        self.img.value = _png(fig)
        self.status.value = self.status_text()

    def bins(self):
        allv = np.concatenate([np.asarray(v, float) for v in self.draws.values()] +
                              ([np.array([self.t_obs])] if self.t_obs is not None else []))
        allv = allv[np.isfinite(allv)]
        if allv.size == 0:
            return np.linspace(0, 1, 41)
        lo, hi = allv.min(), allv.max()
        if hi - lo < 1e-12:
            lo, hi = lo - 0.5, hi + 0.5
        total = max(len(v) for v in self.draws.values())
        nb = int(np.clip(3 * total ** (1 / 3), 15, 70))
        pad = 0.04 * (hi - lo)
        return np.linspace(lo - pad, hi + pad, nb + 1)

    def draw_hist(self, ax, kind, edges):
        r, t = ROWS[kind], np.asarray(self.draws[kind])
        s = self.summary(kind)
        if len(t):
            tail = t[t >= self.t_obs] if self.t_obs is not None else t[:0]
            ax.hist(t, edges, color=r["color"], alpha=0.3)
            ax.hist(tail, edges, color=r["color"], alpha=0.75)
            ax.hist(t, edges, histtype="step", color=r["color"], lw=0.8)
        if s:
            ax.axvline(s["c"], color="black", ls="--", lw=1.4)
            ax.text(s["c"], 1.0, " ĉ", transform=ax.get_xaxis_transform(), fontsize=10, va="top")
        if self.t_obs is not None:
            ax.axvline(self.t_obs, color=OBS_COLOR, lw=2)
            ax.text(self.t_obs, 0.88, " t_obs", transform=ax.get_xaxis_transform(), fontsize=9,
                    color=OBS_COLOR, va="top")
        if s:
            verdict = "reject H₀" if s["reject"] else "don't reject H₀"
            txt = f"{s['n']} draws   ĉ = {s['c']:.3g}   p-value = {s['p']:.3g}   →  {verdict}"
        elif self.available(kind):
            txt = "no draws yet"
        else:
            txt = "needs the true joint distribution"
        ax.text(1, 1.02, txt, transform=ax.transAxes, ha="right", va="bottom", fontsize=9.5,
                color=r["color"])
        ax.set_ylabel("count", fontsize=8)
        ax.tick_params(labelbottom=True)
        _clean(ax)

    def draw_compare(self, ax, edges):
        """QQ plot: quantiles of the permutation draws against quantiles of the
        unconditional draws. On the diagonal where the two null distributions agree."""
        ax.set_title("Null distributions of T, compared (QQ plot)", fontsize=10.5, loc="left")
        tp, tu = (np.asarray(self.draws[k], float) for k in ("perm", "uncond"))
        tp, tu = tp[np.isfinite(tp)], tu[np.isfinite(tu)]
        lo, hi = edges[0], edges[-1]
        if len(tp) >= 20 and len(tu) >= 20:
            m = min(len(tp), len(tu), 500)
            probs = (np.arange(m) + 0.5) / m
            qu, qp = np.quantile(tu, probs), np.quantile(tp, probs)
            ax.plot([lo, hi], [lo, hi], color=GRAY, lw=1, zorder=1)
            ax.scatter(qu, qp, s=10, color=ROWS["perm"]["color"], lw=0, alpha=0.8, zorder=2,
                       label=f"quantiles ({len(tp)} perm., {len(tu)} uncond. draws)")
            a = self.w_alpha.value
            cu, cp = np.quantile(tu, 1 - a), np.quantile(tp, 1 - a)
            ax.plot([cu], [cp], "s", ms=7, mfc="none", mec="black", mew=1.4, zorder=3,
                    label=f"ĉ of each ({1 - a:g} quantiles)")
            if self.t_obs is not None:
                ax.axhline(self.t_obs, color=OBS_COLOR, lw=1.2, ls=":", zorder=1)
                ax.axvline(self.t_obs, color=OBS_COLOR, lw=1.2, ls=":", zorder=1, label="t_obs")
            ax.legend(fontsize=7.5, frameon=False, loc="center right")
            ax.set_xlim(lo, hi), ax.set_ylim(lo, hi)
        else:
            msg = ("needs at least 20 draws in each row below" if self.available("uncond") else
                   "needs the unconditional row, which needs\nthe true joint distribution")
            ax.text(0.5, 0.5, msg, transform=ax.transAxes, ha="center", va="center", color=GRAY,
                    fontsize=9)
            ax.set_xticks([]), ax.set_yticks([])
        ax.set_xlabel("unconditional quantiles of T", fontsize=8.5)
        ax.set_ylabel("permutation quantiles of T", fontsize=8.5)
        _clean(ax)

    def status_text(self):
        if self.error:
            return f"<span style='color:#b2182b'><b>Statistic error:</b> {self.error}</span>"
        return (f"<span style='font-size:115%'>t_obs = {self.t_obs:.4g}. Dark bars: draws with T ≥ t_obs "
                f"(their fraction is the p-value). Dashed line: ĉ, the {1 - self.w_alpha.value:g} quantile "
                f"of the draws; reject when t_obs &gt; ĉ.</span>")


# ---------------------------------------------------------------------- repeating the experiment
class Repeat:
    """Run the whole experiment many times: draw a new dataset from R_s, run the
    permutation test (B permutations), and also the unconditional test (critical
    value from M_NULL draws from P x Q). With s = 0 the rejection rate is the level;
    with s > 0 it is the power."""

    def __init__(self, obs, statistic="abs(cor(x, y))", alpha=0.05, B=200, N=N_EXPERIMENTS,
                 run=True, show=True):
        self.obs = obs
        obs.listeners.append(lambda what: self.reset() if what == "settings" else None)
        self.stat = _StatisticBox(statistic, inspect.stack()[1].frame.f_globals, self.reset)
        self.w_alpha = W.Dropdown(options=ALPHAS, value=alpha, description="α",
                                  layout=W.Layout(width="130px"), style={"description_width": "20px"})
        self.w_alpha.observe(lambda _: self.render(), names="value")
        self.w_B = W.Dropdown(options=[100, 200, 500, 1000], value=B, description="B permutations",
                              layout=W.Layout(width="220px"), style={"description_width": "110px"})
        self.w_B.observe(lambda _: self.reset(), names="value")
        self.w_N = W.Dropdown(options=[200, 500, 1000, 2000, 5000, 10000], value=N,
                              description="experiments", layout=W.Layout(width="200px"),
                              style={"description_width": "80px"})
        self.w_N.observe(lambda _: self.reset(), names="value")
        self.progress = W.IntProgress(min=0, max=1, value=0, layout=W.Layout(width="220px",
                                                                            visibility="hidden"))
        self.img = W.Image(format="png")
        self.status = W.HTML()
        self.ui = W.VBox([self.stat.ui,
                          W.HBox([_button("Run", lambda _: self.run(), "90px", "primary"),
                                  self.w_N, self.w_B, self.w_alpha, self.progress]),
                          self.status, self.img])
        self.reset()
        if show:
            display(self.ui)
        if run:
            self.run()

    def reset(self, _=None):
        self.rng = np.random.default_rng(REP_SEED + 10)
        self.t_obs, self.t_star = [], []           # one entry per experiment
        self.kx, self.ky = [], []                  # # x, # y above the Q_MARK quantile
        self.null = None                           # unconditional null draws, computed on first use
        self.error = self.stat.error
        if self.obs.joint is None and not self.error:
            self.error = "needs the true joint distribution (not available for your own data)"
        self.render()

    def run(self):
        """Run w_N fresh experiments (from the same seed, so a rerun with the same
        settings gives the same picture)."""
        self.reset()
        if self.error:
            return
        o, B, k = self.obs, self.w_B.value, self.w_N.value
        self.status.value = "<span style='font-size:115%'>running …</span>"
        self.progress.max, self.progress.value = k, 0
        self.progress.layout.visibility = "visible"
        try:
            if self.null is None:
                nrng = np.random.default_rng(REP_SEED + 20)
                self.null = np.array([self.stat(*M.sample_null(o.joint, nrng, o.w_n.value, o.s))
                                      for _ in range(M_NULL)])
            for _ in range(k):
                x, y = o.joint.sample(self.rng, o.w_n.value, o.s)
                qx, qy = M.marginal_quantiles(o.joint.name, o.s, Q_MARK)
                self.kx.append(int(np.sum(x > qx)))
                self.ky.append(int(np.sum(y > qy)))
                self.t_obs.append(self.stat(x, y))
                self.t_star.append(np.array([self.stat(x, self.rng.permutation(y)) for _ in range(B)]))
                if len(self.t_obs) % 25 == 0:
                    self.progress.value = len(self.t_obs)
        except Exception as e:                     # noqa: BLE001
            self.error = f"{type(e).__name__}: {e}"
        self.progress.layout.visibility = "hidden"
        self.render()

    def results(self):
        a = self.w_alpha.value
        t = np.asarray(self.t_obs)
        c = np.array([np.quantile(ts, 1 - a) for ts in self.t_star])
        p = np.array([np.mean(ts >= to) for ts, to in zip(self.t_star, t)])
        c_unc = float(np.quantile(self.null, 1 - a))
        return t, c, p, c_unc, t > c, t > c_unc

    def render(self):
        o = self.obs
        fig = Figure(figsize=(16, 4.6), layout="constrained")
        a1, a2, a3 = fig.subplots(1, 3, width_ratios=[0.75, 1, 1.5])
        for ax in (a1, a2, a3):
            _clean(ax)
        a = self.w_alpha.value
        N = len(self.t_obs)
        a1.set_title("Overall rejection rate", fontsize=10.5, loc="left")
        a2.set_title("Permutation p-values", fontsize=10.5, loc="left")
        a3.set_title("Rejection rate within groups of similar datasets", fontsize=10.5, loc="left")
        if N == 0:
            for ax in (a1, a2, a3):
                ax.text(0.5, 0.5, "press Run", transform=ax.transAxes, ha="center",
                        va="center", color=GRAY, fontsize=9)
            self.img.value = _png(fig)
            self.status.value = self.status_text(None)
            return
        t, c, p, c_unc, rej_p, rej_u = self.results()
        top = 2.5 * a
        for j, (rej, kind) in enumerate(((rej_p, "perm"), (rej_u, "uncond"))):
            r, m = ROWS[kind], rej.mean()
            se = np.sqrt(max(m * (1 - m), a * (1 - a)) / N)
            a1.bar([j], [m], 0.6, color=r["color"], alpha=0.8)
            a1.errorbar([j], [m], 2 * se, fmt="none", ecolor="black", elinewidth=0.8, capsize=4)
            a1.text(j, m + 2 * se, f"{m:.3f}\n", ha="center", va="bottom", fontsize=9)
            top = max(top, m + 2 * se)
        a1.axhline(a, color="black", ls=":", lw=1, label=f"α = {a:g}")
        a1.legend(fontsize=8, frameon=False, loc="upper left")
        a1.set_xticks([0, 1], ["perm.", "uncond."], fontsize=9)
        a1.set_xlim(-0.6, 1.6)
        a1.set_ylim(0, min(1.05, 1.45 * top))
        a1.set_ylabel("rejection rate  (± 2 SE)", fontsize=9)
        a1.set_xlabel(f"{N} experiments", fontsize=9)

        a2.hist(p, np.linspace(0, 1, 21), color=ROWS["perm"]["color"], alpha=0.5, edgecolor="white")
        a2.axhline(N / 20, color="black", ls=":", lw=1, label="uniform")
        a2.set_xlabel("p-value = fraction of permuted T ≥ t_obs", fontsize=9)
        a2.legend(fontsize=8, frameon=False)

        self.draw_groups(a3, rej_p, rej_u, a)
        self.img.value = _png(fig)
        self.status.value = self.status_text((rej_p, rej_u))

    def groups(self, max_groups=10):
        """Experiments grouped by (# x, # y above the Q_MARK quantile): the most common
        groups, sorted by # x - # y and then # x, the rest pooled as "other". If that leaves
        more than 30% in "other" (larger n), group by the difference # x - # y instead."""
        N = len(self.kx)
        for by in ("pair", "difference"):
            keys = (list(zip(self.kx, self.ky)) if by == "pair" else
                    [kx - ky for kx, ky in zip(self.kx, self.ky)])
            counts = {}
            for k in keys:
                counts[k] = counts.get(k, 0) + 1
            keep = [k for k, c in sorted(counts.items(), key=lambda kc: -kc[1])
                    if c >= max(3, 0.01 * N)][:max_groups]
            keep.sort(key=(lambda k: (k[0] - k[1], k[0])) if by == "pair" else (lambda k: k))
            idx = {k: g for g, k in enumerate(keep)}
            labels = np.array([idx.get(k, len(keep)) for k in keys])
            if by == "difference" or np.mean(labels == len(keep)) <= 0.3:
                break
        names = [f"({k[0]}, {k[1]})" if by == "pair" else f"{k:+d}" for k in keep]
        if (labels == len(keep)).any():
            names.append("other")
        return labels, names, by

    def draw_groups(self, ax, rej_p, rej_u, a):
        labels, names, by = self.groups()
        G = len(names)
        w, top = 0.38, 2.5 * a
        for j, (rej, kind) in enumerate(((rej_p, "perm"), (rej_u, "uncond"))):
            r = ROWS[kind]
            m = np.array([np.sum(labels == g) for g in range(G)])
            rates = np.array([rej[labels == g].mean() for g in range(G)])
            se = np.sqrt(np.maximum(rates * (1 - rates), a * (1 - a)) / m)
            pos = np.arange(G) + (j - 0.5) * w
            ax.bar(pos, rates, w * 0.92, color=r["color"], alpha=0.8, label=r["label"])
            ax.errorbar(pos, rates, 2 * se, fmt="none", ecolor="black", elinewidth=0.7, capsize=0,
                        alpha=0.6)
            top = max(top, (rates + 2 * se).max())
        ax.axhline(a, color="black", ls=":", lw=1, label=f"α = {a:g}")
        shares = [np.mean(labels == g) for g in range(G)]
        ax.set_xticks(np.arange(G), [f"{nm}\n{100 * sh:.0f}%" for nm, sh in zip(names, shares)],
                      fontsize=8)
        what = "(# x, # y)" if by == "pair" else "# x − # y"
        ax.set_xlabel(f"group: {what} above the {Q_MARK:g} quantile  /  share of experiments",
                      fontsize=9)
        ax.set_ylabel("rejection rate in the group  (± 2 SE)", fontsize=9)
        ax.set_ylim(0, min(1.02, 1.1 * top))
        ax.legend(fontsize=8, frameon=False, loc="upper left", ncol=3)

    def status_text(self, rej):
        if self.error:
            return f"<span style='color:#b2182b'><b>Can't run:</b> {self.error}</span>"
        o = self.obs
        what = "level (H₀ is true)" if o.s == 0 else "power (H₀ is false)"
        head = (f"Each experiment: a new dataset of n = {o.w_n.value} pairs from {o.joint.name} with "
                f"s = {o.s:g}, so the rejection rate estimates the <b>{what}</b>. ")
        if rej is None:
            return f"<span style='font-size:115%'>{head}Press <b>Run</b> to run the experiments.</span>"
        N = len(rej[0])
        se = lambda r: np.sqrt(max(r.mean() * (1 - r.mean()), 1e-12) / N)
        return (f"<span style='font-size:115%'>{head}After {N} experiments: permutation "
                f"{rej[0].mean():.3f} (± {2 * se(rej[0]):.3f}), unconditional {rej[1].mean():.3f} "
                f"(± {2 * se(rej[1]):.3f}).</span>")
