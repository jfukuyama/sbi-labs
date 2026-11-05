"""Interactive displays for the lecture-20 election-night activity.

    from app import Observed, Samples, Compare, Grow
    obs = Observed(m=20)                       # one observed night + model settings
    Samples(obs)                               # repeated one-night samples from each model
    Compare(obs, ["true", "param"])            # draw from each scheme, one histogram each
    Grow(obs)                                  # the same two distributions as m (or G) grows
    Coverage(obs)                              # interval coverage: oracle vs parametric bootstrap

Other schemes for Compare: "naive" (resample races) and "night" (resample nights).

The model and resampling rules live in election.py; this file only draws
pictures and wires up buttons. Figures are rendered to PNG and shown in an
ipywidgets Image, so the app works with the ordinary inline matplotlib backend.
"""

import io

import ipywidgets as W
import numpy as np
from IPython.display import display
from matplotlib.figure import Figure

from scipy.stats import norm

import election as E

CORRECT, WRONG = np.array([0.165, 0.471, 0.839]), np.array([0.914, 0.906, 0.886])
TRUE_C, NAIVE_C, NIGHT_C, PARAM_C = "#2a78d6", "#eb6834", "#1baf7a", "#eb6834"
DARK, GRAY, MISS_C = "#333333", "#777777", "#d1452f"

DATA_SEED, REP_SEED = 681, 2026

# The "true" settings: the model the notebook treats as the truth. They are chosen so
# that 18 of 20 correct is a fairly typical night. "Reset to true settings" returns here.
TRUE_SETTINGS = dict(tau=1.0, sigma=0.7, omega=0.3, m=20)

PRESETS = {
    "True settings": {k: v for k, v in TRUE_SETTINGS.items() if k != "m"},
    "More local variation": dict(tau=1.0, sigma=3.0, omega=0.75),
    "Less early information": dict(tau=1.0, sigma=1.0, omega=3.0),
}


def _png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=90)
    return buf.getvalue()


def _button(label, cb, width="130px", style=""):
    b = W.Button(description=label, button_style=style, layout=W.Layout(width=width, height="34px"))
    b.on_click(cb)
    return b


def _cell(G, m, width=5.0):
    """Cell size in inches for a G x m grid."""
    return min(0.28, width / m)


def draw_grid(ax, C, title="", row_labels=None, right_labels=None, fade=None,
              cell_text=None, col_labels=None, col_title=None, fs=8):
    """A G x m grid of correctness indicators: dark = correct call, light = wrong.
    fade (G x m bool) washes out cells; cell_text (G x m str) writes in cells."""
    G, m = C.shape
    rgb = np.where(C[..., None] == 1, CORRECT, WRONG)
    if fade is not None:
        rgb = np.where(fade[..., None], 0.25 * rgb + 0.75, rgb)
    ax.imshow(rgb, aspect="equal", interpolation="nearest")
    if G * m <= 4000:
        ax.set_xticks(np.arange(-0.5, m, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, G, 1), minor=True)
        ax.grid(which="minor", color="white", lw=1 if fs >= 8 else 0.5)
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    show_rows = G <= 30
    ax.set_yticks(range(G) if show_rows and row_labels else [])
    if show_rows and row_labels:
        ax.set_yticklabels(row_labels, fontsize=fs, family="monospace")
    if col_labels is not None and m <= 40:
        ax.set_xticks(range(m))
        ax.set_xticklabels(col_labels, fontsize=7, rotation=90, family="monospace")
        ax.set_xlabel(col_title or "", fontsize=fs)
    else:
        ax.set_xticks([])
        ax.set_xlabel(col_title or f"{m} races", fontsize=fs)
    if show_rows and right_labels:
        for i, t in enumerate(right_labels):
            ax.text(m - 0.5 + 0.4, i, t, va="center", fontsize=fs, family="monospace", color=DARK)
    if cell_text is not None and m <= 40 and G <= 30:
        for (i, j), t in np.ndenumerate(cell_text):
            if t:
                ax.text(j, i, t, ha="center", va="center", fontsize=6.5,
                        color="white" if C[i, j] == 1 and not (fade is not None and fade[i, j]) else DARK)
    ax.set_title(title, fontsize=fs + 2, loc="left")


LOLLIPOP_MAX = 50     # plot counts as lollipops when the estimate has at most this many steps


def _lollipops(ax, x, step, color, shift=0.0):
    """Counts of each possible value as lollipops. The values x + shift lie on a lattice
    with spacing `step` (shift undoes any centering). Returns the counts."""
    k, n = np.unique(np.round((np.asarray(x) + shift) / step).astype(int), return_counts=True)
    v = k * step - shift
    ax.vlines(v, 0, n, color=color, lw=1.6)
    ax.plot(v, n, "o", color=color, ms=4.5)
    return n


def _acc_labels(C):
    return [f"{k:>3}/{C.shape[1]}" for k in C.sum(axis=1)]


# ---------------------------------------------------------------------- data
class Observed:
    """The observed history plus the model settings. Panels attached to it
    clear themselves whenever the data or the model changes."""

    def __init__(self, m=TRUE_SETTINGS["m"], tau=TRUE_SETTINGS["tau"], sigma=TRUE_SETTINGS["sigma"],
                 omega=TRUE_SETTINGS["omega"], select=None, center=False, seed=DATA_SEED, show=True):
        self.select = select            # e.g. 0.9: search seeds for a history with 90% correct
        self.selected = select is not None
        self.center = center            # plot estimate minus its center, or raw accuracy
        self.seed = seed
        self.listeners = []
        self._ref = None
        self.m = m                      # races on the observed night (fixed; no slider)
        self._build_widgets(tau, sigma, omega)
        self.regenerate()
        if show:
            display(self.ui)

    def _build_widgets(self, tau, sigma, omega):
        st, lay = {"description_width": "110px"}, W.Layout(width="330px")

        def fs(v, lo, hi, step, d):
            return W.FloatSlider(value=v, min=lo, max=hi, step=step, description=d,
                                 continuous_update=False, style=st, layout=lay)

        self.w = dict(tau=fs(tau, 0.05, 4, 0.05, "τ  shared swing"),
                      sigma=fs(sigma, 0.1, 10, 0.1, "σ  local surprise"),
                      omega=fs(omega, 0, 6, 0.05, "ω  signal noise"))
        self.preset = W.Dropdown(options=["(custom)"] + list(PRESETS), value="(custom)",
                                 description="preset", style=st, layout=lay)
        self.reveal = W.Checkbox(value=False, description="reveal shared swings S_i")
        self._busy = False
        for k, s in self.w.items():
            s.observe(self._param_changed, names="value")
        self.preset.observe(self._preset_changed, names="value")
        self.reveal.observe(lambda _: self.render(), names="value")
        buttons = [_button("Reset to true settings", self._reset_true, "200px", "info"),
                   _button("Draw a new observed history", self._new_data, "230px")]
        if self.select is not None:
            buttons.append(_button(f"Selected example ({self.select:.0%} correct)", self._to_selected, "250px"))
        self.img = W.Image(format="png")
        self.status = W.HTML()
        note = W.HTML("<span style='font-size:90%'>ω: <b>less noise = more information</b> "
                      "(ω = 0: the market sees S exactly)</span>")
        self.ui = W.VBox([
            W.HBox([W.VBox([self.preset, self.w["tau"], self.w["sigma"], self.w["omega"]]),
                    W.VBox([note, self.reveal])]),
            W.HBox(buttons), self.status, self.img])

    @property
    def params(self):
        """Model settings plus the data size. The observed data are one night (G = 1)."""
        return {"G": 1, "m": self.m, **{k: s.value for k, s in self.w.items()}}

    @property
    def model(self):
        p = self.params
        return dict(tau=p["tau"], sigma=p["sigma"], omega=p["omega"])

    # -- callbacks
    def _param_changed(self, _):
        if not self._busy:
            self.preset.value = "(custom)"
            self.regenerate()

    def _preset_changed(self, ch):
        if ch["new"] in PRESETS:
            self._busy = True
            for k, v in PRESETS[ch["new"]].items():
                self.w[k].value = v
            self._busy = False
            self.regenerate()

    def _reset_true(self, _):
        """Back to TRUE_SETTINGS and the original observed data."""
        self._busy = True
        for k, v in TRUE_SETTINGS.items():
            if k in self.w:
                self.w[k].value = v
        self.preset.value = "(custom)"
        self._busy = False
        self.seed = DATA_SEED
        self.selected = self.select is not None
        self.regenerate()

    def _new_data(self, _):
        self.selected = False
        self.seed += 1
        self.regenerate()

    def _to_selected(self, _):
        self.selected = True
        self.regenerate()

    # -- data
    def regenerate(self):
        p = self.params
        self.note = ""
        s = self.seed
        if self.selected:
            k = round(self.select * p["G"] * p["m"])
            for s in range(self.seed, self.seed + 20_000):
                d = E.simulate_nights(np.random.default_rng(s), **p)
                if d["C"].sum() == k:
                    break
            else:
                s = self.seed
                self.note = (f"<br><i>No history with exactly {k} correct found in 20,000 seeds; "
                             f"showing an unselected one.</i>")
        self.used_seed = s
        self.data = E.simulate_nights(np.random.default_rng(s), **p)
        self.C = self.data["C"]
        self.a_hat = self.C.mean()
        self.a = E.true_accuracy(**self.model)
        between, within = E.variance_terms(**self.model)
        G, m = p["G"], p["m"]
        self.sd_true = np.sqrt(between / G + within / (G * m))
        self.sd_naive = np.sqrt(self.a_hat * (1 - self.a_hat) / (G * m))
        self._ref = None
        self.render()
        for f in self.listeners:
            f()

    def reference(self):
        """A large sample of a_hat from fresh histories (the true sampling distribution)."""
        if self._ref is None:
            p = self.params
            R = int(min(5000, 2e7 // (p["G"] * p["m"])))
            C = E.simulate_nights(np.random.default_rng(12345), R * p["G"], p["m"], **self.model)["C"]
            self._ref = C.reshape(R, -1).mean(axis=1)
        return self._ref

    def xrange(self):
        if not self.center:                      # raw scale: cover both distributions
            L = 4.5 * max(self.sd_true, self.sd_naive, 1e-3)
            lo, hi = min(self.a, self.a_hat) - L, max(self.a, self.a_hat) + L
            return max(lo, -0.02), min(hi, 1.02)
        L = min(1.0, 4.5 * max(self.sd_true, self.sd_naive, 1e-3))
        return -L, L

    # -- picture
    def row_labels(self, data, reveal):
        lab = []
        for i, (x, s) in enumerate(zip(data["X"], data["S"])):
            t = f"X={x:+.2f} → {'A' if x > 0 else 'B'}"
            lab.append(t + (f"  S={s:+.2f}" if reveal else ""))
        return lab

    def render(self):
        p, C = self.params, self.C
        G, m = C.shape
        h = G * _cell(G, m, 7.0) + (1.6 if G == 1 else 1.0)
        fig = Figure(figsize=(11, max(1.9, h)), layout="constrained")
        ax = fig.add_subplot()
        col = [f"{y:+.2f}" for y in self.data["Y"][0]] if G == 1 else None
        draw_grid(ax, C, row_labels=self.row_labels(self.data, self.reveal.value),
                  right_labels=_acc_labels(C), col_labels=col,
                  col_title="final margin Y (A − B) in each race" if G == 1 else None,
                  title=f"Observed: one night, {m} races.   "
                        f"■ dark = correct call, ■ light = wrong.   $\\hat p$ = {self.a_hat:.3f}")
        self.img.value = _png(fig)
        how = (f"<b>Selected example</b> (seed {self.used_seed}): chosen because it has "
               f"{self.C.sum()} of {self.C.size} correct." if self.selected else
               f"Unselected draw (data seed {self.used_seed}).")
        self.status.value = how + self.note


# ---------------------------------------------------------------------- repeated samples
class Samples:
    """K repeated samples of one night (m races) from each model, side by side:
    the true model (new S, eta, eps for every sample) and the fitted model
    (every call iid Bernoulli(p_hat), with p_hat from the observed night)."""

    def __init__(self, obs, K=10, show=True):
        self.obs = obs
        obs.listeners.append(self.reset)
        self.K = W.IntSlider(value=K, min=1, max=50, description="K  samples",
                             continuous_update=False, style={"description_width": "110px"},
                             layout=W.Layout(width="330px"))
        self.K.observe(self.reset, names="value")
        self.img = W.Image(format="png", layout=W.Layout(max_width="100%"))
        self.ui = W.VBox([W.HBox([self.K, _button("New samples", self.draw, "150px")]), self.img])
        self.reset()
        if show:
            display(self.ui)

    def reset(self, _=None):
        self.rng = np.random.default_rng(REP_SEED + 7)
        self.draw()

    def draw(self, _=None):
        o, K = self.obs, self.K.value
        m = o.C.shape[1]
        d = E.simulate_nights(self.rng, K, m, **o.model)
        Cf = E.parametric_bootstrap_history(o.a_hat, K, m, self.rng)
        cell = min(0.28, 5.2 / m)
        fig = Figure(figsize=(13, max(1.9, K * cell + 1.1)), layout="constrained")
        ax1, ax2 = fig.subplots(1, 2)
        draw_grid(ax1, d["C"], row_labels=[f"{k + 1:>2}: X={x:+.2f} → {'A' if x > 0 else 'B'}"
                                           for k, x in enumerate(d["X"])],
                  right_labels=_acc_labels(d["C"]), fs=7,
                  title=f"True model: {K} sample{'s' if K > 1 else ''} of one night")
        draw_grid(ax2, Cf, row_labels=[f"{k + 1:>2}" for k in range(K)], right_labels=_acc_labels(Cf), fs=7,
                  title=f"Fitted model: {K} sample{'s' if K > 1 else ''}, iid Bernoulli($\\hat p$ = {o.a_hat:.2f})")
        ax1.title.set_color(TRUE_C)
        ax2.title.set_color(PARAM_C)
        self.img.value = _png(fig)


# ---------------------------------------------------------------------- comparison panel
SCHEMES = {
    "true": dict(label="True process", color=TRUE_C, button="+1 new history", offset=0),
    "naive": dict(label="Naive race bootstrap", color=NAIVE_C, button="+1 naive resample", offset=1),
    "night": dict(label="Night bootstrap", color=NIGHT_C, button="+1 night resample", offset=2),
    "param": dict(label="Parametric bootstrap: iid Bernoulli($\\hat p$)", color=PARAM_C,
                  button="+1 parametric", offset=3),
}


class Compare:
    """Draw datasets one at a time from several schemes and overlay their histograms.

    true:  a fresh history from the model (new S, eta, eps)    -> plots p̂ (− a if centered)
    naive: G*m race rows resampled from the pooled observed table -> plots p̂* (− p̂)
    night: G whole nights resampled from the observed history     -> plots p̂* (− p̂)
    param: G*m independent Bernoulli(p̂) calls (fitted iid model)   -> plots p̂* (− p̂)
    (p̂ = fraction of correct calls; a = its mean under the true model.)
    """

    def __init__(self, obs, schemes=("true", "naive"), show=True):
        self.obs, self.schemes = obs, list(schemes)
        obs.listeners.append(self.reset)
        b1 = [_button(SCHEMES[k]["button"], (lambda k: lambda _: self.add(k, 1))(k), "160px")
              for k in self.schemes]
        bn = [_button(f"+{n} each", (lambda n: lambda _: self.add_each(n))(n), "110px")
              for n in (10, 100, 1000)]
        self.img = W.Image(format="png")
        self.status = W.HTML()
        self.ui = W.VBox([W.HBox(b1), W.HBox(bn + [_button("Clear", self.reset, "80px")]),
                          self.status, self.img])
        self.reset()
        if show:
            display(self.ui)

    # -- drawing
    def reset(self, _=None):
        self.rng = {k: np.random.default_rng(REP_SEED + SCHEMES[k]["offset"]) for k in self.schemes}
        self.draws = {k: [] for k in self.schemes}
        self.last = {k: None for k in self.schemes}
        self.render()

    def draw_one(self, kind):
        o, rng = self.obs, self.rng[kind]
        G, m = o.C.shape
        if kind == "true":
            d = E.simulate_nights(rng, G, m, **o.model)
            return dict(C=d["C"], rows=["A" if x > 0 else "B" for x in d["X"]])
        if kind == "param":
            return dict(C=E.parametric_bootstrap_history(o.a_hat, G, m, rng), rows=None)
        if kind == "naive":
            idx = E.naive_bootstrap(o.C, rng)
            return dict(C=o.C.ravel()[idx].reshape(G, m), rows=None)
        rows = E.night_bootstrap(o.C, rng)
        return dict(C=o.C[rows], rows=[f"n{r + 1}" for r in rows])

    def add(self, kind, n):
        for _ in range(n):
            d = self.draw_one(kind)
            self.draws[kind].append(d["C"].mean())
        self.last[kind] = d
        self.render()

    def add_each(self, n):
        for k in self.schemes:
            for _ in range(n):
                d = self.draw_one(k)
                self.draws[k].append(d["C"].mean())
            self.last[k] = d
        self.render()

    def center(self, kind):
        if not self.obs.center:
            return 0.0
        return self.obs.a if kind == "true" else self.obs.a_hat

    # -- picture
    def render(self):
        o = self.obs
        G, m = o.C.shape
        k = len(self.schemes)
        cell = min(0.13, 3.0 / m, 2.6 / G)      # keep the grids small
        hg = G * cell + 0.6
        fig = Figure(figsize=(10, hg + 2.2 * k), layout="constrained")
        gs = fig.add_gridspec(1 + k, k, height_ratios=[hg] + [2.2] * k)
        for j, kind in enumerate(self.schemes):
            ax = fig.add_subplot(gs[0, j])
            sch, d = SCHEMES[kind], self.last[kind]
            if d is None:
                ax.axis("off")
                ax.text(0, 0.5, f"{sch['label']}: no draws yet", color=GRAY, fontsize=8,
                        transform=ax.transAxes)
                continue
            sym = "$\\hat p$" if kind == "true" else "$\\hat p^*$"
            draw_grid(ax, d["C"], row_labels=d["rows"], right_labels=_acc_labels(d["C"]) if G <= 30 else None,
                      title=f"{sch['label']}: newest  {sym} = {d['C'].mean():.3f}", fs=6)
            ax.title.set_color(sch["color"])
        axs = []
        for j, kind in enumerate(self.schemes):
            axs.append(fig.add_subplot(gs[1 + j, :], sharex=axs[0] if axs else None))
            self.draw_hist(axs[-1], kind)
        self.img.value = _png(fig)
        self.status.value = self.status_text()

    def draw_hist(self, ax, kind):
        """One scheme's estimates as a count histogram (one panel per scheme, shared x),
        or as lollipops, one per possible value, when Gm <= LOLLIPOP_MAX."""
        o = self.obs
        G, m = o.C.shape
        lo, hi = o.xrange()
        sch = SCHEMES[kind]
        x = np.asarray(self.draws[kind]) - self.center(kind)
        # Bin width: the Freedman-Diaconis rule, 2 * IQR * n^(-1/3), for each scheme with
        # enough draws; take the smallest, so the narrowest histogram still gets enough
        # bins and they shrink as draws accumulate. Every panel uses that same width, so
        # heights stay comparable. At most 200 bins across the plot, at least 8, and
        # the width is a whole multiple of the lattice step 1/(Gm) the estimates live on,
        # so no bin is systematically empty.
        step = 1 / (G * m)
        fd = [2 * np.subtract(*np.percentile(v, [75, 25])) * len(v) ** (-1 / 3)
              for v in self.draws.values() if len(v) >= 10]
        fd = [f for f in fd if f > 0]
        w = min(fd) if fd else (hi - lo) / 8
        w = float(np.clip(w, (hi - lo) / 200, (hi - lo) / 8))
        w = step * max(1, int(np.ceil(w / step - 1e-9)))
        edges = (np.arange(np.floor(lo / w) - 1, np.ceil(hi / w) + 2) - 0.5) * w
        sd = f", SD {x.std():.4f}" if len(x) > 1 else ""
        ax.set_title(f"{sch['label']}   ({len(x)} draw{'' if len(x) == 1 else 's'}{sd})",
                     fontsize=9.5, loc="left", color=sch["color"])
        counts = np.zeros(1)
        if len(x) and G * m <= LOLLIPOP_MAX:
            counts = _lollipops(ax, x, step, sch["color"], shift=self.center(kind))
            ax.axvline(x[-1], color=sch["color"], ls="--", lw=1.2)
        elif len(x):
            counts = np.histogram(x, edges)[0]
            ax.hist(x, edges, color=sch["color"], alpha=0.45)
            ax.hist(x, edges, histtype="step", color=sch["color"], lw=1)
            ax.axvline(x[-1], color=sch["color"], ls="--", lw=1.2)
        else:
            ax.text(0.5, 0.5, f"Press {sch['button']}", transform=ax.transAxes, ha="center", color=GRAY)
        top = 5                                  # y limit grows in 1-2-5 steps, so bars rarely rescale
        while top < 1.1 * counts.max():
            top = top * 2 if str(top)[0] in "15" else top * 5 // 2
        ax.set_ylim(0, top)
        ax.set_ylabel("count", fontsize=8)
        if o.center:
            ax.axvline(0, color=GRAY, lw=0.8)
            xl = "$\\hat p - a$" if kind == "true" else "$\\hat p^* - \\hat p$"
        else:
            if kind != "true":
                ax.axvline(o.a_hat, color=GRAY, lw=0.9)
                ax.annotate(f"observed $\\hat p$ = {o.a_hat:.2f}", (o.a_hat, 0.97),
                            xycoords=("data", "axes fraction"), xytext=(3, 0),
                            textcoords="offset points", fontsize=8, color=GRAY, va="top")
            xl = "$\\hat p$ from a new history" if kind == "true" else "$\\hat p^*$"
        ax.set_xlim(lo, hi)
        ax.set_xlabel(xl, fontsize=9, color=sch["color"])
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(labelsize=8, labelbottom=True)

    def status_text(self):
        o = self.obs
        return (f"<span style='font-size:90%'>Dashed lines = newest draw. Bar heights are counts. "
                f"Observed p̂ = {o.a_hat:.3f}.</span>")


# ---------------------------------------------------------------------- more data
SIZES = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]


class Grow:
    """Grow the data one direction at a time: more races per night (G fixed) or
    more nights (m fixed). The fixed size has its own slider; the model comes from
    the Observed panel.

    At each size:
      true:  K fresh histories from the model                 -> p̂
      param: one observed history, then K draws from iid Bernoulli(p̂) -> p̂*.
             The history starts from the observed data and grows: extra races on
             the observed nights (same S_i, X_i, new local surprises), or extra nights.
    Fresh histories use the night-level shortcut: given (S_i, X_i), night i's number of
    correct calls is Binomial(m, q_i) with q_i = Phi(sign(X_i) S_i / sigma).
    """

    K = 4000

    def __init__(self, obs, grow="m", show=True):
        self.obs = obs
        obs.listeners.append(self.reset)
        self.which = W.ToggleButtons(options=[("more races per night (G fixed)", "m"),
                                              ("more nights (m fixed)", "G")], value=grow)
        self.which.style.button_width = "230px"
        st, lay = {"description_width": "110px"}, W.Layout(width="330px")
        self.fixed = dict(G=W.IntSlider(value=1, min=1, max=100, description="G  nights", style=st,
                                        layout=lay, continuous_update=False),
                          m=W.IntSlider(value=obs.params["m"], min=1, max=200, description="m  races / night",
                                        style=st, layout=lay, continuous_update=False))
        for w in self.fixed.values():
            w.observe(self.reset, names="value")
        self.step = W.IntSlider(value=0, min=0, max=len(SIZES) - 1, readout=False,
                                continuous_update=False, description="size",
                                layout=W.Layout(width="330px"))
        self.play = W.Play(value=0, min=0, max=len(SIZES) - 1, interval=1500)
        W.jslink((self.play, "value"), (self.step, "value"))
        self.label = W.HTML()
        self.img = W.Image(format="png", layout=W.Layout(max_width="100%"))
        self.which.observe(self.reset, names="value")
        self.step.observe(lambda _: self.render(), names="value")
        self.ui = W.VBox([self.which, W.HBox(list(self.fixed.values())),
                          W.HBox([self.play, self.step, self.label]), self.img])
        self.reset()
        if show:
            display(self.ui)

    def sizes(self, k):
        """(G, m) at step k."""
        G, m = self.fixed["G"].value, self.fixed["m"].value
        return (G, SIZES[k]) if self.which.value == "m" else (SIZES[k], m)

    def reset(self, _=None):
        mod, o = self.obs.model, self.obs
        self.fixed["G"].disabled = self.which.value == "G"      # the size being grown has no slider
        self.fixed["m"].disabled = self.which.value == "m"
        self.a = o.a
        Gmax, mmax = self.sizes(len(SIZES) - 1)
        self.history = self.grow_history(Gmax, mmax)
        self.results = {}
        for k in range(len(SIZES)):
            self.results[k] = self.compute(k)
        self.sd_max = 1.08 * max(r[s].std() for r in self.results.values() for s in ("true", "param"))
        # One x-range for every size, so the histograms visibly narrow as the data grow.
        allx = np.concatenate([r[s] for r in self.results.values() for s in ("true", "param")])
        pad = 0.03 * np.ptp(allx) + 0.01
        self.xlim = (max(allx.min() - pad, -0.02), min(allx.max() + pad, 1.02))
        if self.step.value != 0:
            self.step.value = 0                  # triggers render
        else:
            self.render()

    def grow_history(self, Gmax, mmax):
        """The observed history, extended to Gmax nights x mmax races."""
        d, mod = self.obs.data, self.obs.model
        G0, m0 = d["C"].shape
        rng = np.random.default_rng(REP_SEED + 9)
        if mmax > m0:                            # more races on the observed nights
            eps = rng.normal(0, mod["sigma"], (G0, mmax - m0))
            Y = np.hstack([d["Y"], d["S"][:, None] + eps])
            C = (d["X"][:, None] * Y > 0).astype(int)
        else:
            C = d["C"][:, :mmax]
        if Gmax > G0:                            # more nights
            C = np.vstack([C, E.simulate_nights(rng, Gmax - G0, C.shape[1], **mod)["C"]])
        return C

    def compute(self, k):
        G, m = self.sizes(k)
        mod = self.obs.model
        rng = np.random.default_rng(REP_SEED + 10 + k)
        S = rng.normal(0, mod["tau"], (self.K, G))
        X = S + rng.normal(0, mod["omega"], (self.K, G))
        q = norm.cdf(np.sign(X) * S / mod["sigma"])
        true = rng.binomial(m, q).sum(axis=1) / (G * m)
        a_hat = self.history[:G, :m].mean()
        param = E.parametric_bootstrap_estimates(a_hat, G, m, self.K, rng)
        return dict(true=true, param=param, a_hat=a_hat, G=G, m=m)

    def render(self):
        k = self.step.value
        r = self.results[k]
        G, m = r["G"], r["m"]
        grow = self.which.value
        self.label.value = (f"<b>{grow} = {SIZES[k]}</b>&nbsp;&nbsp;(G = {G}, m = {m}, "
                            f"{G * m} races in all)")
        fig = Figure(figsize=(13, 5.2), layout="constrained")
        gs = fig.add_gridspec(2, 2, width_ratios=[3, 1.6])
        lo, hi = self.xlim
        step = 1 / (G * m)
        w = step * max(1, int(np.ceil((hi - lo) / 60 / step)))
        edges = (np.arange(np.floor(lo / w) - 1, np.ceil(hi / w) + 2) - 0.5) * w
        ax0 = None
        for i, (kind, color, lab, title) in enumerate([
                ("true", TRUE_C, "$\\hat p$ from a new history", "True process"),
                ("param", PARAM_C, "$\\hat p^*$",
                 f"Parametric bootstrap: iid Bernoulli($\\hat p$),  observed $\\hat p$ = {r['a_hat']:.3f}")]):
            ax = fig.add_subplot(gs[i, 0], sharex=ax0)
            ax0 = ax0 or ax
            x = r[kind]
            e = edges[(edges >= x.min() - w) & (edges <= x.max() + w)]   # no outline along empty bins
            counts = ax.hist(x, e, color=color, alpha=0.45)[0]
            ax.hist(x, e, histtype="step", color=color, lw=1)
            top = counts.max()                   # rug below the axis: one tick per value that occurs
            ax.vlines(np.unique(x), -0.11 * top, -0.03 * top, color=color, lw=0.8)
            ax.axhline(0, color=GRAY, lw=0.6)
            ax.set_ylim(-0.13 * top, 1.08 * top)
            ax.set_yticks([t for t in ax.get_yticks() if 0 <= t <= 1.08 * top])
            if kind == "param":
                ax.axvline(r["a_hat"], color=GRAY, lw=0.9)
            ax.set_xlim(lo, hi)
            ax.set_title(f"{title}   (SD {x.std():.4f})", fontsize=9.5, loc="left", color=color)
            ax.set_xlabel(lab, fontsize=9, color=color)
            ax.set_ylabel("count", fontsize=8)
            ax.tick_params(labelsize=8, labelbottom=True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
        ax = fig.add_subplot(gs[:, 1])
        n = np.array(SIZES[:k + 1])
        for kind, color, lab in [("true", TRUE_C, "true process"), ("param", PARAM_C, "parametric bootstrap")]:
            sd = [self.results[j][kind].std() for j in range(k + 1)]
            ax.plot(n, sd, "o-", color=color, lw=1.5, ms=5, label=lab)
        ax.set_xscale("log")
        ax.set_xticks(SIZES, [str(v) for v in SIZES])
        ax.set_xlim(SIZES[0] / 1.5, SIZES[-1] * 1.5)
        ax.set_ylim(0, self.sd_max)
        ax.set_xlabel(f"{grow}  ({'races per night' if grow == 'm' else 'nights'})", fontsize=9)
        ax.set_ylabel("SD of the histogram", fontsize=9)
        ax.legend(fontsize=8, frameon=False)
        ax.tick_params(labelsize=8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        self.img.value = _png(fig)


# ---------------------------------------------------------------------- coverage
class Coverage:
    """Repeat the whole procedure on fresh histories from the true model, and record how
    often each 95% interval for the accuracy contains the true a.

    Both intervals invert the relationship r = â − a; they differ in where the
    distribution of r comes from:
      oracle: fresh histories from the true model (needs the true τ, σ, ω)
      param:  the fitted iid Bernoulli(â) model (the parametric bootstrap)
    """

    SHOW = 40
    METHODS = {"oracle": ("Oracle: â_new − a from the true model", TRUE_C),
               "param": ("Parametric bootstrap: â* − â from iid Bernoulli(â)", PARAM_C)}

    def __init__(self, obs, B=1000, show=True):
        self.obs, self.B = obs, B
        obs.listeners.append(self.reset)
        b = [_button(f"+{k} histor{'y' if k == 1 else 'ies'}", (lambda k: lambda _: self.add(k))(k), "140px")
             for k in (1, 10, 100, 500)]
        self.img = W.Image(format="png")
        self.status = W.HTML()
        self.ui = W.VBox([W.HBox(b + [_button("Clear", self.reset, "80px")]), self.status, self.img])
        self.reset()
        if show:
            display(self.ui)

    def intervals(self, a_hat, rng):
        o = self.obs
        G, m = o.C.shape
        a_hat = np.atleast_1d(a_hat)
        R_true = o.reference() - o.a                                      # oracle: true distribution of â − a
        R_star = E.parametric_bootstrap_estimates(a_hat, G, m, self.B, rng) - a_hat[:, None]
        out = {"oracle": E.difference_interval(a_hat, R_true),
               "param": E.difference_interval(a_hat, R_star)}
        return {k: tuple(np.clip(v, 0, 1)) for k, v in out.items()}    # a is a probability

    def reset(self, _=None):
        self.rng = np.random.default_rng(REP_SEED + 11)
        self.lo = {k: np.empty(0) for k in self.METHODS}
        self.hi = {k: np.empty(0) for k in self.METHODS}
        self.observed = self.intervals(self.obs.a_hat, np.random.default_rng(REP_SEED + 12))
        self.render()

    def add(self, k):
        o = self.obs
        G, m = o.C.shape
        C = E.simulate_nights(self.rng, k * G, m, **o.model)["C"]
        a_hat = C.reshape(k, G * m).mean(axis=1)
        for key, (lo, hi) in self.intervals(a_hat, self.rng).items():
            self.lo[key] = np.append(self.lo[key], lo)
            self.hi[key] = np.append(self.hi[key], hi)
        self.render()

    def render(self):
        o = self.obs
        K = len(self.lo["oracle"])
        fig = Figure(figsize=(10, 3.8), layout="constrained")
        axs = fig.subplots(1, 2, sharex=True, sharey=True)
        s = slice(max(0, K - self.SHOW), K)
        if K:
            allv = np.concatenate([np.r_[self.lo[k][s], self.hi[k][s]] for k in self.METHODS])
            xlo, xhi = min(allv.min(), o.a), max(allv.max(), o.a)
            pad = 0.05 * (xhi - xlo + 1e-9)
            xlo, xhi = xlo - pad, xhi + pad
        else:
            xlo, xhi = o.a - 0.3, o.a + 0.3
        for ax, (key, (label, col)) in zip(axs, self.METHODS.items()):
            lo, hi = self.lo[key], self.hi[key]
            cov = (lo <= o.a) & (o.a <= hi)
            for j, i in enumerate(range(s.start, K)):
                ax.plot([lo[i], hi[i]], [j, j], color=TRUE_C if cov[i] else MISS_C, lw=1.6,
                        marker="|" if hi[i] - lo[i] < 1e-9 else None)
            ax.axvline(o.a, color=DARK, lw=1)
            ax.set_title(f"{label}\ncovers a: {cov.mean():.1%} of {K}" if K else label,
                         fontsize=9, loc="left", color=col)
            ax.set_yticks([])
            ax.set_xlabel("95% interval for a   (blue = contains a, red = misses)", fontsize=8)
            for sp in ("top", "right", "left"):
                ax.spines[sp].set_visible(False)
            ax.tick_params(labelsize=8)
        axs[0].set_xlim(xlo, xhi)
        if not K:
            axs[0].text(0.05, 0.5, "Press a + button", transform=axs[0].transAxes, color=GRAY)
        self.img.value = _png(fig)
        (ol, oh), (pl, ph) = [(v[0][0], v[1][0]) for v in self.observed.values()]
        G, m = o.C.shape
        self.status.value = (
            f"<span style='font-size:90%'>Each history: {G} night{'s' if G > 1 else ''} × {m} races from the "
            f"true model; true a = {o.a:.3f}. Newest {self.SHOW} intervals shown, newest at the top.<br>"
            f"Observed data (â = {o.a_hat:.3f}): oracle interval [{ol:.3f}, {oh:.3f}], "
            f"parametric bootstrap interval [{pl:.3f}, {ph:.3f}].</span>")
