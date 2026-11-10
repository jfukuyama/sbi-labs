"""Interactive displays for the lecture-21 nonparametric bootstrap notebook.

    from app import Observed, Compare
    obs = Observed()                                  # truth, n, parametric family, one observed sample
    Compare(obs, "np.mean(x)")                        # estimator as an expression in x ...
    Compare(obs, lambda x: np.quantile(x, 0.9))       # ... or any Python function of the data

Compare shows three rows, one for each distribution we can simulate datasets from:
    truth          P                 (what we would do if we knew P)
    nonparametric  P̂ = empirical     (resample the observed data with replacement)
    parametric     P̂_par = fitted    (draw from the fitted parametric model)
and three columns: the distribution, the newest few simulated datasets, and the
estimates from every simulated dataset so far.

Truths and families live in bootmodels.py. Figures are rendered to PNG and shown
in an ipywidgets Image, so the app works with the ordinary inline backend.
"""

import inspect
import io
import re
from collections import deque

import ipywidgets as W
import numpy as np
from IPython.display import display
from matplotlib import patheffects
from matplotlib.figure import Figure
from scipy import stats
from scipy.integrate import cumulative_trapezoid

import bootmodels as M

ROWS = {
    "truth": dict(label="Truth", dist="P (true distribution)", color="#222222", offset=0),
    "np": dict(label="Nonparametric bootstrap", dist="P̂ (empirical distribution)",
               color="#b2182b", offset=1),
    "par": dict(label="Parametric bootstrap", dist="P̂_par (fitted model)", color="#2166ac", offset=2),
}
GRAY = "#888888"
DATA_SEED, REP_SEED = 681, 2121
SIZES = [5, 10, 20, 50, 100, 200, 500, 1000]
N_SHOW = 5          # newest datasets shown in the middle column


def _png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=90)
    return buf.getvalue()


def _button(label, cb, width="130px", style=""):
    b = W.Button(description=label, button_style=style, layout=W.Layout(width=width, height="34px"))
    b.on_click(cb)
    return b


def _clean(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=8)


# ---------------------------------------------------------------------- observed data
class Observed:
    """The true distribution, the sample size, the parametric family, and one
    observed sample. Panels attached to it reset when any of these change.

    truth: a key of bootmodels.TRUTHS, or your own bootmodels.Truth."""

    def __init__(self, truth="Normal(9, 3²)", n=10, family="normal", df=4,
                 seed=DATA_SEED, show=True):
        self.truths = dict(M.TRUTHS)
        if isinstance(truth, M.Truth):
            self.truths[truth.name] = truth
            truth = truth.name
        self.seed = seed
        self.listeners = []
        st, lay = {"description_width": "120px"}, W.Layout(width="360px")
        self.w_truth = W.Dropdown(options=list(self.truths), value=truth, description="true distribution",
                                  style=st, layout=lay)
        self.w_n = W.SelectionSlider(options=SIZES, value=n, description="n  sample size",
                                     continuous_update=False, style=st, layout=lay)
        self.w_family = W.Dropdown(options=list(M.FAMILIES), value=family, description="parametric family",
                                   style=st, layout=lay)
        self.w_df = W.IntSlider(value=df, min=1, max=12, description="degree (log-poly)",
                                continuous_update=False, style=st, layout=lay)
        for w in (self.w_truth, self.w_n):
            w.observe(lambda _: self.regenerate(), names="value")
        for w in (self.w_family, self.w_df):
            w.observe(lambda _: self.refit(), names="value")
        self.img = W.Image(format="png")
        self.status = W.HTML()
        self.ui = W.VBox([
            W.HBox([W.VBox([self.w_truth, self.w_n]), W.VBox([self.w_family, self.w_df])]),
            _button("Draw a new observed sample", self._new_data, "240px"),
            self.status, self.img])
        self.regenerate(notify=False)
        if show:
            display(self.ui)

    @property
    def truth(self):
        return self.truths[self.w_truth.value]

    def _new_data(self, _):
        self.seed += 1
        self.regenerate()

    def regenerate(self, notify=True):
        self.x = self.truth.sample(np.random.default_rng(self.seed), self.w_n.value)
        self.refit(notify)

    def refit(self, notify=True):
        self.w_df.disabled = not self.w_family.value.startswith("log-poly")
        try:
            self.fitted, self.fit_error = M.fit(self.w_family.value, self.x, self.w_df.value), None
        except (ValueError, np.linalg.LinAlgError) as e:
            self.fitted, self.fit_error = None, str(e)
        self.render()
        if notify:
            for f in self.listeners:
                f()

    def xlim(self):
        lo, hi = self.truth.xlim or (self.x.min(), self.x.max())
        lo, hi = min(lo, self.x.min()), max(hi, self.x.max())
        pad = 0.03 * (hi - lo)
        return lo - pad, hi + pad

    def draw_cdf(self, ax, g):
        x = np.sort(self.x)
        ax.plot(g, _cdf_from_pdf(self.truth.pdf, g), color=ROWS["truth"]["color"], lw=2, label="true CDF")
        if self.fitted is not None:
            ax.plot(g, _cdf_from_pdf(self.fitted.pdf, g), color=ROWS["par"]["color"], lw=2, label="fitted CDF")
        ax.step(np.r_[g[0], x, g[-1]], np.r_[0, np.arange(1, len(x) + 1) / len(x), 1], where="post",
                color=ROWS["np"]["color"], lw=1.6, label="empirical CDF")
        ax.set_ylim(0, 1.02)
        ax.set_ylabel("P(X ≤ t)", fontsize=9)
        ax.set_title("CDFs", fontsize=11, loc="left")
        ax.legend(fontsize=8, frameon=False, loc="lower right")
        _clean(ax)

    def render(self):
        x, (lo, hi) = self.x, self.xlim()
        g = np.linspace(lo, hi, 600)
        fig = Figure(figsize=(13, 3.2), layout="constrained")
        ax, axc = fig.subplots(1, 2, sharex=True)
        ax.hist(x, bins=min(30, max(6, len(x) // 4)), density=True, color="#dddddd", edgecolor="#aaaaaa",
                label="observed sample (histogram)")
        ax.plot(x, np.zeros_like(x), "|", color=ROWS["np"]["color"], ms=14, mew=1.2, alpha=0.8)
        ax.plot(g, self.truth.pdf(g), color=ROWS["truth"]["color"], lw=2, label="true density")
        if self.fitted is not None:
            ax.plot(g, self.fitted.pdf(g), color=ROWS["par"]["color"], lw=2,
                    label=f"fitted: {self.fitted.name}")
        ax.set_xlim(lo, hi)
        ax.set_ylim(bottom=0)
        ax.set_title(f"Observed sample: n = {len(x)} from {self.truth.name}", fontsize=11, loc="left")
        ax.set_ylabel("density", fontsize=9)
        ax.legend(fontsize=8, frameon=False, loc="upper right")
        _clean(ax)
        self.draw_cdf(axc, g)
        self.img.value = _png(fig)
        msg = f"Data seed {self.seed}."
        if self.fit_error:
            msg += f" <span style='color:#b2182b'><b>Parametric fit failed:</b> {self.fit_error}</span>"
        self.status.value = f"<span style='font-size:90%'>{msg}</span>"


# ---------------------------------------------------------------------- estimators
def _cdf_from_pdf(pdf, g):
    """CDF on the grid g by integrating the density numerically."""
    return np.clip(cumulative_trapezoid(pdf(g), g, initial=0), 0, 1)


def make_estimator(expr, namespace=None):
    """An expression in x (a numpy array of the data), e.g. 'np.quantile(x, 0.9)'.
    Names from `namespace` (the notebook's variables) are available too."""
    ns = {"np": np, "stats": stats, **(namespace or {})}
    f = eval("lambda x: " + expr, ns)
    f.label = expr
    return f


def _label(est):
    """Text for the T(x) box: the expression itself, a lambda's body, or name(x)."""
    if isinstance(est, str):
        return est
    if getattr(est, "label", None):
        return est.label
    name = getattr(est, "__name__", "")
    if name == "<lambda>":
        try:
            src = inspect.getsource(est)
            m = re.search(r"lambda\s+(\w+)\s*:\s*(.*)", src, re.S)
            arg, rest = m.group(1), m.group(2)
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
            if arg == "x" and body:
                return body
        except (OSError, TypeError, AttributeError):
            pass
        return "(function passed in)"
    return f"{name}(x)" if name else "(function passed in)"


# ---------------------------------------------------------------------- the comparison
class Compare:
    """Simulate datasets from the truth, from the empirical distribution, and from
    the fitted parametric model, and accumulate the estimate T(dataset) for each.

    estimator: a string (an expression in x) or any function of a 1-d numpy array
    that returns a number. The text box accepts a new expression at any time."""

    def __init__(self, obs, estimator="np.mean(x)", show=True):
        self.obs = obs
        obs.listeners.append(self.reset)
        # the caller's (notebook's) variables, so the text box can use functions defined there
        self.namespace = inspect.stack()[1].frame.f_globals
        self.text = W.Text(value=_label(estimator), description="T(x) =",
                           continuous_update=False, layout=W.Layout(width="520px"),
                           style={"description_width": "50px"})
        self.text.observe(self._new_expr, names="value")
        self.est = make_estimator(estimator, self.namespace) if isinstance(estimator, str) else estimator
        groups = []
        for kind, r in ROWS.items():
            lab = W.HTML(f"<b style='color:{r['color']}'>{r['label']}</b>")
            bs = [_button(f"+{k}", (lambda kind, k: lambda _: self.add(k, [kind]))(kind, k), "70px")
                  for k in (1, 100)]
            groups.append(W.VBox([lab, W.HBox(bs)], layout=W.Layout(margin="0 24px 0 0")))
        self.img = W.Image(format="png")
        self.status = W.HTML()
        hint = W.HTML("<span style='font-size:85%; color:#666'>type an expression in <code>x</code> "
                      "(the data, a numpy array) and press Enter; <code>np</code> and "
                      "<code>stats</code> (scipy.stats) are available</span>")
        self.ui = W.VBox([W.HBox([self.text, hint]), W.HBox(groups + [W.VBox([W.HTML("&nbsp;"), _button("Clear", self.reset, "80px")])]),
                          self.status, self.img])
        self.reset()
        if show:
            display(self.ui)

    def _new_expr(self, ch):
        try:
            self.est = make_estimator(ch["new"], self.namespace)
        except (SyntaxError, NameError) as e:
            self.status.value = f"<span style='color:#b2182b'>Couldn't read that expression: {e}</span>"
            return
        self.reset()

    def T(self, x):
        v = np.asarray(self.est(x), float)
        if v.size != 1:
            raise ValueError(f"T(x) should return one number; it returned shape {v.shape}")
        return float(v)

    # -- simulation
    def source(self, kind):
        o = self.obs
        if kind == "truth":
            return o.truth.sample
        if kind == "np":
            return lambda rng, n: rng.choice(o.x, n, replace=True)
        return None if o.fitted is None else o.fitted.sample

    def reset(self, _=None):
        self.rng = {k: np.random.default_rng(REP_SEED + r["offset"]) for k, r in ROWS.items()}
        self.draws = {k: [] for k in ROWS}
        self.recent = {k: deque(maxlen=N_SHOW) for k in ROWS}
        self.error = None
        try:
            self.t_obs = self.T(self.obs.x)
        except Exception as e:                       # noqa: BLE001 -- show any estimator error
            self.t_obs, self.error = None, f"{type(e).__name__}: {e}"
        self.render()

    def add(self, k, kinds=tuple(ROWS)):
        if self.error:
            return
        n = len(self.obs.x)
        try:
            for kind in kinds:
                src = self.source(kind)
                if src is None:
                    continue
                for _ in range(k):
                    d = src(self.rng[kind], n)
                    self.draws[kind].append(self.T(d))
                    self.recent[kind].append(d)
        except Exception as e:                       # noqa: BLE001
            self.error = f"{type(e).__name__}: {e}"
        self.render()

    # -- picture
    def render(self):
        o = self.obs
        fig = Figure(figsize=(16.5, 8.4), layout="constrained")
        gs = fig.add_gridspec(3, 4, width_ratios=[1, 1.15, 1.35, 1.35])
        lo, hi = o.xlim()
        g = np.linspace(lo, hi, 600)
        edges = self.bins()
        ax_d, ax_s, ax_h = [], [], []
        for i, (kind, r) in enumerate(ROWS.items()):
            a1 = fig.add_subplot(gs[i, 0], sharex=ax_d[0] if ax_d else None)
            a2 = fig.add_subplot(gs[i, 1], sharex=a1)
            a3 = fig.add_subplot(gs[i, 2], sharex=ax_h[0] if ax_h else None)
            ax_d.append(a1), ax_s.append(a2), ax_h.append(a3)
            self.draw_dist(a1, kind, g)
            self.draw_samples(a2, kind)
            self.draw_hist(a3, kind, edges)
            a1.set_xlim(lo, hi)
            a1.set_ylabel(r["label"], fontsize=10, color=r["color"], fontweight="bold")
        heads = [(ax_d[0], "Distribution we simulate from"),
                 (ax_s[0], f"Newest {N_SHOW} simulated datasets"),
                 (ax_h[0], "T for every simulated dataset")]
        for ax, t in heads:              # pad leaves room for the draw counts above each histogram
            ax.set_title(t, fontsize=10.5, loc="left", pad=18)
        ax_h[-1].set_xlabel(f"T(x) = {self.text.value}", fontsize=9)
        self.draw_qq(fig.add_subplot(gs[0:2, 3]))
        self.img.value = _png(fig)
        self.status.value = self.status_text()

    def draw_dist(self, ax, kind, g):
        o, c = self.obs, ROWS[kind]["color"]
        if kind == "truth":
            ax.fill_between(g, o.truth.pdf(g), color=c, alpha=0.15)
            ax.plot(g, o.truth.pdf(g), color=c, lw=1.8)
            ax.set_xlabel(o.truth.name, fontsize=8)
        elif kind == "np":
            v, k = np.unique(o.x, return_counts=True)
            ax.vlines(v, 0, k / len(o.x), color=c, lw=1.4)
            ax.plot(v, k / len(o.x), "o", color=c, ms=3)
            ax.set_ylim(0, 1.25 * k.max() / len(o.x))
            ax.set_xlabel(f"mass 1/{len(o.x)} on each observed value", fontsize=8)
        elif o.fitted is None:
            ax.text(0.5, 0.5, f"no fit:\n{o.fit_error}", ha="center", va="center",
                    transform=ax.transAxes, color=c, fontsize=8)
        else:
            ax.fill_between(g, o.fitted.pdf(g), color=c, alpha=0.15)
            ax.plot(g, o.fitted.pdf(g), color=c, lw=1.8)
            ax.set_xlabel(o.fitted.name, fontsize=8)
        ax.set_yticks([])
        if kind != "np":
            ax.set_ylim(bottom=0)
        _clean(ax)

    def draw_samples(self, ax, kind):
        c = ROWS[kind]["color"]
        recent = list(self.recent[kind])[::-1]          # newest on top
        for j, d in enumerate(recent):
            y = N_SHOW - j
            v, k = np.unique(d, return_counts=True)
            ax.scatter(v, np.full(len(v), y), s=14 * k, color=c, alpha=0.55, lw=0)
            ax.text(1.01, y, f"{self.T(d):.3g}", transform=ax.get_yaxis_transform(),
                    fontsize=8, va="center", color=c)
        if not recent:
            ax.text(0.5, 0.5, "no draws yet" if self.source(kind) else "", transform=ax.transAxes,
                    ha="center", color=GRAY, fontsize=9)
        ax.set_ylim(0.3, N_SHOW + 0.7)
        ax.set_yticks([])
        ax.set_xlabel("dot size = how many copies of a value", fontsize=8) if kind == "np" else None
        _clean(ax)

    def bins(self):
        allv = np.concatenate([np.asarray(v) for v in self.draws.values()] +
                              ([np.array([self.t_obs])] if self.t_obs is not None else []))
        allv = allv[np.isfinite(allv)]
        if allv.size == 0:
            return np.linspace(-1, 1, 21)
        lo, hi = allv.min(), allv.max()
        if hi - lo < 1e-12:
            lo, hi = lo - 0.5, hi + 0.5
        total = sum(len(v) for v in self.draws.values())
        nb = int(np.clip(2 * total ** (1 / 3) * 1.5, 10, 80))
        pad = 0.04 * (hi - lo)
        return np.linspace(lo - pad, hi + pad, nb + 1)

    def draw_hist(self, ax, kind, edges):
        r, x = ROWS[kind], np.asarray(self.draws[kind])
        if len(x):
            ax.hist(x, edges, color=r["color"], alpha=0.4)
            ax.hist(x, edges, histtype="step", color=r["color"], lw=1)
            ax.axvline(x.mean(), color=r["color"], lw=2.2,
                       path_effects=[patheffects.withStroke(linewidth=4.5, foreground="white")])
        if self.t_obs is not None:
            ax.axvline(self.t_obs, color=GRAY, lw=1, ls=":")
        sd = f"   mean {x.mean():.3g}   SD {x.std(ddof=1):.3g}" if len(x) > 1 else ""
        ax.text(1, 1.02, f"{len(x)} draw{'' if len(x) == 1 else 's'}{sd}", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=9, color=r["color"])
        ax.set_ylabel("count", fontsize=8)
        ax.tick_params(labelbottom=True)
        _clean(ax)

    def draw_qq(self, ax):
        """Quantiles of each bootstrap distribution against quantiles of the true
        sampling distribution, at probabilities 0.01, ..., 0.99."""
        t = np.asarray(self.draws["truth"])
        ax.set_title("QQ plot against the true sampling distribution", fontsize=10.5, loc="left")
        ax.set_xlabel("quantiles of T, truth", fontsize=9)
        ax.set_ylabel("quantiles of T, bootstrap", fontsize=9)
        _clean(ax)
        others = {k: np.asarray(self.draws[k]) for k in ("np", "par") if len(self.draws[k]) >= 10}
        if len(t) < 10 or not others:
            ax.text(0.5, 0.5, "needs at least 10 truth draws\nand 10 bootstrap draws",
                    transform=ax.transAxes, ha="center", va="center", color=GRAY, fontsize=9)
            ax.set_xticks([]), ax.set_yticks([])
            return
        p = np.linspace(0.01, 0.99, 99)
        qt = np.quantile(t, p)
        allq = [qt]
        for k, v in others.items():
            q = np.quantile(v, p)
            allq.append(q)
            ax.plot(qt, q, "o-", color=ROWS[k]["color"], ms=3, lw=1, label=ROWS[k]["label"])
        lo, hi = min(map(np.min, allq)), max(map(np.max, allq))
        pad = 0.05 * (hi - lo or 1)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=GRAY, lw=1, label="y = x")
        ax.set_xlim(lo - pad, hi + pad), ax.set_ylim(lo - pad, hi + pad)
        ax.set_aspect("equal")
        ax.legend(fontsize=8, frameon=False, loc="upper left")

    def status_text(self):
        if self.error:
            return f"<span style='color:#b2182b'><b>Estimator error:</b> {self.error}</span>"
        return (f"<span style='font-size:90%'>Solid line: the mean of each histogram. Dotted grey line: "
                f"T(x) = {self.t_obs:.4g} on the observed sample. Numbers beside the datasets are their "
                f"T values.</span>")
