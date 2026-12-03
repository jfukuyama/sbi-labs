"""Interactive displays for the lecture-26 emulator-guided ABC demonstration.

    from app import ProposalBuilder, ExpensiveRun
    builder = ProposalBuilder()     # panel 1: cheap draws -> proposal q
    ExpensiveRun(builder)           # panel 2: expensive runs from q

The algorithm lives in emulator.py (and the cubic model in abcsmc.py, copied
unchanged from lecture 18); this file only draws pictures and wires up buttons.
Figures are rendered to PNG and shown in an ipywidgets Image, as in lecture 18.
"""

import io

import ipywidgets as W
import matplotlib
import numpy as np
from IPython.display import display
from matplotlib.figure import Figure

from abcsmc import CubicModel
from emulator import (EMULATORS, KERNELS, N_BINS, EmulatorABC, Pilot,
                      build_proposal)

BLUE, ORANGE, GREEN = "#386b94", "#d98032", "#528c73"
PURPLE, GRAY, DARK, LIGHT = "#8a5a9e", "#777777", "#333333", "#c4c4c4"

RC = {"font.size": 13, "axes.titlesize": 14, "axes.labelsize": 14,
      "axes.spines.top": False, "axes.spines.right": False}

# Panel 1 starts with no cheap draws; panel 2 runs from whatever panel 1 has built.
# The walkthrough (checks/check_walkthrough.py): pilot seed 1, one batch of 1,000
# cheap draws; then expensive seed 2: after +1 five times and a batch of 100 there
# is no match below θ = −0.87, and the next batch of 1,000 brings several.
BUILDER_DEFAULTS = dict(emulator="misses a mode", r=1, eps=0.2, kernel="Gaussian",
                        tau=0.1, delta=0.2, seed=1)
RUN_DEFAULTS = dict(seed=2)
BATCHES = (100, 1_000, 10_000)
MAX_POINTS = 3000          # points drawn per cloud; estimates use every draw
DASH = "–"
YLO, YHI = -4.5, 4.5
CSS = W.HTML("<style>.emuabc, .emuabc .widget-label, .emuabc button, "
             ".emuabc select, .emuabc input, .emuabc .widget-readout "
             "{font-size: 15px !important;}</style>")


def _png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=90)
    return buf.getvalue()


def _fmt(v, spec):
    return DASH if v is None or not np.isfinite(v) else format(v, spec)


def _button(label, cb, width="150px", style=""):
    b = W.Button(description=label, layout=W.Layout(width=width, height="38px"),
                 button_style=style)
    b.on_click(cb)
    return b


_REF = {}


def reference(model, eps):
    """Exact finite-eps ABC posterior on the plotting grid (depends only on eps)."""
    key = round(eps, 10)
    if key not in _REF:
        _REF[key] = model.reference_density(eps)
    return _REF[key]


# ---------------------------------------------------------------------------
# shared drawing
# ---------------------------------------------------------------------------

def _curves(ax, model, eps, emulator, emulator_alpha=1.0):
    xo = model.x_obs[0]
    g = model.grid(600)
    ax.axhspan(xo - eps, xo + eps, color=ORANGE, alpha=0.18, lw=0,
               label=f"$x_{{obs}} \\pm \\epsilon$,  ε = {eps:g}")
    ax.axhline(xo, color=ORANGE, lw=2)
    ax.plot(g, model.f(g), color=DARK, lw=2, label="true simulator mean θ³ − 3θ")
    mean, lab = EMULATORS[emulator]
    ax.plot(g, mean(g), color=PURPLE, lw=2, ls="--", alpha=emulator_alpha,
            label=f"supplied approximate model {lab}")


def _cloud(ax, th, x, acc, col_acc, lab_acc, lab_rej):
    xc = np.clip(x, YLO + 0.1, YHI - 0.1)
    off = x != xc
    rej = ~acc
    ax.scatter(th[rej & ~off], xc[rej & ~off], s=14, facecolor="none",
               edgecolor=GRAY, lw=0.8, alpha=0.5, label=lab_rej)
    for side, marker in ((x > YHI - 0.1, 6), (x < YLO + 0.1, 7)):   # ▲ / ▼ off scale
        sel = rej & off & side
        ax.scatter(th[sel], xc[sel], s=14, color=GRAY, alpha=0.4, marker=marker, lw=0)
    ax.scatter(th[acc], xc[acc], s=22, color=col_acc, label=lab_acc, zorder=3)


def _latest(ax, model, t0, x0):
    ax.plot([t0, t0], [model.f(t0), np.clip(x0, YLO, YHI)], color=GREEN, lw=1.5)
    ax.scatter([t0], [np.clip(x0, YLO + 0.1, YHI - 0.1)], s=260, facecolor="none",
               edgecolor=GREEN, lw=2.5, zorder=4, label="most recent run")


def _finish_top(ax, model, title):
    ax.set_ylim(YLO, YHI)
    ax.set_xlim(model.low, model.high)
    ax.set_ylabel("simulated X")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=10.5, frameon=False, ncol=2)
    ax.tick_params(labelbottom=False)


def _text_rows(ax, title, rows, step=0.087):
    ax.axis("off")
    ax.set_title(title, fontsize=14, loc="left")
    y = 0.97
    for lab, val in rows:
        ax.text(0.0, y, lab, transform=ax.transAxes, fontsize=12.5, va="top")
        ax.text(1.0, y, val, transform=ax.transAxes, fontsize=12.5, va="top",
                ha="right", fontweight="bold")
        y -= step
    return y


def _region_bars(ax, model, bars, title):
    """bars: list of (values, label, style dict) for the three mode regions."""
    x = np.arange(3)
    bw = 0.8 / len(bars)
    for k, (vals, lab, kw) in enumerate(bars):
        ax.bar(x + (k - (len(bars) - 1) / 2) * bw, np.nan_to_num(vals), bw, label=lab, **kw)
    ax.set_xticks(x, [f"θ<{model.cell_edges[0]:.2f}".replace("-", "−"), "middle",
                      f"θ>{model.cell_edges[1]:.2f}"], fontsize=11)
    ax.set_ylim(0, 1)
    ax.set_title(title, fontsize=13)
    ax.legend(loc="upper right", fontsize=10, frameon=False)


def _region_lines(ax, model):
    for e in model.cell_edges:
        ax.axvline(e, color=LIGHT, lw=1, ls=(0, (2, 4)))


def _draw_q(ax, prop, g, label="proposal q"):
    if prop.kernel == "histogram" and not prop.fallback:
        dens = prop.share_kernel * prop.k / (prop.K * prop.h) + \
            (1 - prop.share_kernel) / (prop.model.high - prop.model.low)
        ax.stairs(dens, prop.edges, color=PURPLE, lw=2, label=label)
    else:
        ax.plot(g, prop.pdf(g), color=PURPLE, lw=2, label=label)


# ---------------------------------------------------------------------------
# Panel 1: build the proposal from cheap draws
# ---------------------------------------------------------------------------

class ProposalBuilder:
    """Cheap draws from the emulator, their matches, and the proposal q."""

    def __init__(self, show=True, **settings):
        self.model = CubicModel()
        self._listeners = []
        self.version = 0
        self._build_widgets({**BUILDER_DEFAULTS, **settings})
        self.reset()
        if show:
            display(self.ui)

    def _build_widgets(self, d):
        style = {"description_width": "initial"}
        self.w = {
            "emulator": W.ToggleButtons(options=list(EMULATORS), value=d["emulator"]),
            "r": W.BoundedFloatText(value=d["r"], min=0, max=50, step=0.25,
                                    description="emulator noise / true noise (SD)",
                                    layout=W.Layout(width="320px"), style=style),
            "eps": W.BoundedFloatText(value=d["eps"], min=0.01, max=5, step=0.05,
                                      description="tolerance ε",
                                      layout=W.Layout(width="180px"), style=style),
            "seed": W.IntText(value=d["seed"], description="cheap seed",
                              layout=W.Layout(width="170px"), style=style),
            "kernel": W.ToggleButtons(options=list(KERNELS), value=d["kernel"]),
            "tau": W.BoundedFloatText(value=d["tau"], min=0.005, max=5, step=0.05,
                                      description="kernel τ",
                                      layout=W.Layout(width="160px"), style=style),
            "delta": W.BoundedFloatText(value=d["delta"], min=0.01, max=1, step=0.05,
                                        description="prior share δ",
                                        layout=W.Layout(width="190px"), style=style),
        }
        # emulator, r, eps, kernel, tau, delta: same cheap draws, new q
        for k in ("emulator", "r", "eps", "kernel", "tau", "delta"):
            self.w[k].observe(lambda _: self._changed(), names="value")
        self.w["seed"].observe(lambda _: self.reset(), names="value")

        self.b_reset = _button("Reset", self.reset, style="warning")
        self.b_one = _button("+1 cheap draw", lambda _: self._advance(1))
        self.b_batch = _button("+ batch of", lambda _: self._advance(self.batch.value),
                               "110px")
        self.batch = W.Dropdown(options=[(f"{b:,}", b) for b in BATCHES], value=1000,
                                layout=W.Layout(width="100px"))
        self.show_ref = W.Checkbox(value=False,
                                   description="show exact ABC posterior with tolerance ε",
                                   indent=False, layout=W.Layout(width="340px"))
        self.show_ref.observe(lambda _: self.render(), names="value")

        self.image = W.Image(format="png", layout=W.Layout(width="100%"))
        self.status = W.HTML(layout=W.Layout(width="100%"))
        ws = self.w
        lab = lambda t: W.HTML(f"<b>{t}</b>&nbsp;")
        self.ui = W.VBox([
            CSS,
            W.HBox([lab("cheap model:"), ws["emulator"]]),
            W.HBox([ws["r"], ws["eps"], ws["seed"]]),
            W.HBox([lab("kernel:"), ws["kernel"], ws["tau"], ws["delta"]]),
            W.HBox([self.b_reset, self.b_one, self.b_batch, self.batch]),
            self.image,
            W.HBox([self.show_ref], layout=W.Layout(padding="0 0 0 60px")),
            self.status])
        self.ui.add_class("emuabc")

    # -- state ------------------------------------------------------------------
    def settings(self):
        return {k: wid.value for k, wid in self.w.items()}

    def on_change(self, callback):
        self._listeners.append(callback)

    def reset(self, _=None):
        self.pilot = Pilot(self.model, self.w["seed"].value)
        self._changed()

    def _advance(self, n):
        self.pilot.extend(n)
        self._changed()

    def _changed(self):
        s = self.settings()
        self.w["tau"].disabled = s["kernel"] != "Gaussian"
        self.match = self.pilot.matches(s["r"], s["eps"], s["emulator"])
        self.proposal = build_proposal(self.pilot, s["r"], s["eps"], s["kernel"],
                                       s["tau"], s["delta"], s["emulator"])
        self.version += 1
        self.render()
        for cb in self._listeners:
            cb()

    def snapshot(self):
        """What panel 2 needs: the proposal (a fixed copy), eps and the emulator."""
        s = self.settings()
        return dict(proposal=self.proposal, eps=s["eps"], emulator=s["emulator"],
                    cheap_calls=len(self.pilot), version=self.version)

    # -- rendering --------------------------------------------------------------
    def render(self):
        with matplotlib.rc_context(RC):
            fig = Figure(figsize=(15, 9.8), layout="constrained")
            gs = fig.add_gridspec(2, 2, width_ratios=[3, 1.05], height_ratios=[1.1, 1.15])
            ax_top = fig.add_subplot(gs[0, 0])
            ax_bot = fig.add_subplot(gs[1, 0], sharex=ax_top)
            self._top(ax_top)
            self._bottom(ax_bot)
            self._right(fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1]))
        self.image.value = _png(fig)
        self.status.value = self._status_html()

    def _top(self, ax):
        m, s, p = self.model, self.settings(), self.pilot
        _curves(ax, m, s["eps"], s["emulator"])
        n = len(p)
        title = f"Cheap draws from the emulator ({n:,} so far, noise SD {s['r']:g} × {m.sigma:g})"
        if n:
            keep = slice(max(0, n - MAX_POINTS), None)
            x = p.outputs(s["r"], s["emulator"])
            _cloud(ax, p.theta[keep], x[keep], self.match[keep], PURPLE,
                   "cheap match", "cheap rejection")
            mean = EMULATORS[s["emulator"]][0]
            t0, x0 = p.theta[-1], x[-1]
            ax.plot([t0, t0], [mean(t0), np.clip(x0, YLO, YHI)], color=GREEN, lw=1.5)
            ax.scatter([t0], [np.clip(x0, YLO + 0.1, YHI - 0.1)], s=260, facecolor="none",
                       edgecolor=GREEN, lw=2.5, zorder=4, label="most recent cheap draw")
            if n > MAX_POINTS:
                title += f"; latest {MAX_POINTS:,} shown"
        _finish_top(ax, m, title)

    def _bottom(self, ax):
        m, s, prop = self.model, self.settings(), self.proposal
        g = m.grid()
        ref = reference(m, s["eps"])
        ymax = 1.35 * ref.max()
        centers = prop.centers
        if prop.K:
            h, _ = np.histogram(centers, bins=prop.edges, density=True)
            ax.stairs(h, prop.edges, fill=True, color=PURPLE, alpha=0.15,
                      label="cheap matches (histogram)")
        ax.plot(g, prop.prior(g), color=GRAY, ls=":", lw=1.5, label="prior")
        _draw_q(ax, prop, g, "proposal q" + (" = prior (no cheap matches yet)"
                                             if prop.fallback else ""))
        if prop.pdf(g).max() > ymax:
            ax.text(m.high, ymax, "q off scale ↑", fontsize=10, color=PURPLE,
                    ha="right", va="top")
        if self.show_ref.value:
            ax.plot(g, ref, color=DARK, lw=2, ls="--", label=f"exact ABC posterior, ε={s['eps']:g}")
        _region_lines(ax, m)
        row = -0.09 * ymax
        if prop.K:
            show = centers[-MAX_POINTS:]
            ax.scatter(show, np.full(len(show), row), s=14, color=PURPLE, alpha=0.4, lw=0)
            ax.text(m.high, row, " cheap matches", va="center", fontsize=10, color=PURPLE,
                    clip_on=False)
        ax.axhline(0, color=LIGHT, lw=0.8)
        ax.set_ylim(2.0 * row, ymax)
        ax.set_yticks([v for v in ax.get_yticks() if 0 <= v <= ymax])
        ax.set_xlim(m.low, m.high)
        ax.set_xlabel("θ")
        ax.set_ylabel("density")
        ax.set_title(f"The proposal: q = (1 − δ) × kernel estimate + δ × prior", fontsize=13)
        ax.legend(loc="upper left", fontsize=10, frameon=False, ncol=2,
                  bbox_to_anchor=(0, 1.02))

    def _right(self, ax_txt, ax_bar):
        m, s, prop, p = self.model, self.settings(), self.proposal, self.pilot
        n, K = len(p), prop.K
        mass, outside = prop.region_masses()
        rows = [
            ("cheap calls", f"{n:,}"),
            ("cheap matches K", f"{K:,}"),
            ("cheap acceptance rate", _fmt(K / n if n else np.nan, ".1%")),
            ("kernel", "—" if prop.fallback else
             (f"Gaussian, τ = {prop.tau:g}" if prop.kernel == "Gaussian"
              else f"histogram, {N_BINS} bins")),
            ("prior share δ", f"{prop.delta:g}"),
            ("q mass outside the prior", f"{outside:.3f}"),
            ("largest possible weight 1/δ", f"{1 / prop.delta:.3g}"),
        ]
        _text_rows(ax_txt, "The proposal so far", rows)
        _region_bars(ax_bar, m, [
            (mass, "proposal q", dict(color=PURPLE, alpha=0.6)),
            (m.reference_masses(s["eps"]), "exact posterior",
             dict(facecolor="none", edgecolor=DARK, lw=1.5))],
            "Mass in each mode region")

    def _status_html(self):
        prop, p = self.proposal, self.pilot
        if not len(p):
            body = ("No cheap draws yet, so q is the prior. Press <b>+1 cheap draw</b> or "
                    "<b>+ batch of</b> to draw θ from the prior and run the cheap model.")
        else:
            body = (f"<b>q = {prop.describe()}.</b> Changing the kernel, τ, δ, the cheap "
                    "model, its noise or ε re-uses the same cheap draws. "
                    "Panel 2 runs the expensive simulator from this q: press its "
                    "<b>Reset</b> to load it.")
        return f"<div style='font-size:17px; line-height:1.45'>{body}</div>"


# ---------------------------------------------------------------------------
# Panel 2: expensive runs from the proposal
# ---------------------------------------------------------------------------

class ExpensiveRun:
    """Draw from panel 1's proposal and run the true simulator."""

    def __init__(self, builder, show=True, **settings):
        self.builder = builder
        self.model = builder.model
        d = {**RUN_DEFAULTS, **settings}
        style = {"description_width": "initial"}
        self.seed_w = W.IntText(value=d["seed"], description="expensive seed",
                                layout=W.Layout(width="190px"), style=style)
        self.seed_w.observe(lambda _: self.reset(), names="value")
        self.b_reset = _button("Reset (load q from panel 1)", self.reset, "250px",
                               style="warning")
        self.b_one = _button("+1 proposal", lambda _: self._advance(1))
        self.b_batch = _button("+ batch of", lambda _: self._advance(self.batch.value),
                               "110px")
        self.batch = W.Dropdown(options=[(f"{b:,}", b) for b in BATCHES], value=100,
                                layout=W.Layout(width="100px"))
        self.hist_view = W.ToggleButtons(options=["raw", "weighted"], value="raw")
        self.show_ref = W.Checkbox(value=False,
                                   description="show exact ABC posterior with tolerance ε",
                                   indent=False, layout=W.Layout(width="340px"))
        for wid in (self.hist_view, self.show_ref):
            wid.observe(lambda _: self.render(), names="value")
        self.image = W.Image(format="png", layout=W.Layout(width="100%"))
        self.status = W.HTML(layout=W.Layout(width="100%"))
        self.changed_note = W.HTML()
        self.ui = W.VBox([
            CSS,
            W.HBox([self.seed_w, self.changed_note]),
            W.HBox([self.b_reset, self.b_one, self.b_batch, self.batch]),
            self.image,
            W.HBox([W.HTML("<b>accepted histogram:</b>&nbsp;"), self.hist_view,
                    W.HTML("&nbsp;&nbsp;"), self.show_ref],
                   layout=W.Layout(padding="0 0 0 60px")),
            self.status])
        self.ui.add_class("emuabc")
        builder.on_change(self._update_note)
        self.reset()
        if show:
            display(self.ui)

    def reset(self, _=None):
        snap = self.builder.snapshot()
        self.snap = snap
        self.abc = EmulatorABC(snap["proposal"], snap["eps"], self.seed_w.value)
        g = self.model.grid()
        q = snap["proposal"].pdf(g)
        ref = reference(self.model, snap["eps"])
        # fixed density axis for this run: does not change with the view toggles
        self.dens_ymax = 1.2 * max(ref.max(), min(q.max(), 3 * ref.max()),
                                   self.abc.expected_raw_density(g).max())
        self._update_note(render=False)
        self.render()

    def _update_note(self, render=False):
        stale = self.builder.version != self.snap["version"]
        self.changed_note.value = ("&nbsp;&nbsp;<b style='color:#b0533c'>Panel 1 has "
                                   "changed: press Reset to use its new proposal.</b>"
                                   if stale else "")

    def _advance(self, n):
        self.abc.propose(n)
        self.render()

    # -- rendering --------------------------------------------------------------
    def render(self):
        with matplotlib.rc_context(RC):
            fig = Figure(figsize=(15, 9.8), layout="constrained")
            gs = fig.add_gridspec(2, 2, width_ratios=[3, 1.05], height_ratios=[1.1, 1.15])
            ax_top = fig.add_subplot(gs[0, 0])
            ax_bot = fig.add_subplot(gs[1, 0], sharex=ax_top)
            self._top(ax_top)
            self._bottom(ax_bot)
            self._right(fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1]))
        self.image.value = _png(fig)
        self.status.value = self._status_html()

    def _top(self, ax):
        m, a = self.model, self.abc
        _curves(ax, m, a.eps, self.snap["emulator"], emulator_alpha=0.4)
        d = a.draws()
        n = a.n_proposals
        title = f"Expensive runs from q ({a.n_expensive:,} so far, true noise σ = {m.sigma:g})"
        if n:
            ins = d["inside"]
            keep = np.flatnonzero(ins)[-MAX_POINTS:]
            _cloud(ax, d["theta"][keep], d["x"][keep], d["accepted"][keep], BLUE,
                   "expensive match", "expensive rejection")
            if ins[-1]:
                _latest(ax, m, d["theta"][-1], d["x"][-1])
            if a.n_expensive > MAX_POINTS:
                title += f"; latest {MAX_POINTS:,} shown"
        _finish_top(ax, m, title)

    def _bottom(self, ax):
        m, a = self.model, self.abc
        prop = a.proposal
        g = m.grid()
        ymax = self.dens_ymax
        weighted = self.hist_view.value == "weighted"
        theta, w = a.matches()
        bins = prop.edges
        if len(theta):
            h, _ = np.histogram(theta, bins=bins, weights=w if weighted else None,
                                density=True)
            ax.stairs(h, bins, fill=True, color=BLUE, alpha=0.35,
                      label=("expensive matches, weighted by π/q" if weighted else
                             "expensive matches, raw counts"))
            if h.max() > ymax:
                ax.text(m.high, ymax, "histogram\noff scale ↑", fontsize=10,
                        color=BLUE, ha="right", va="top")
        ax.plot(g, prop.prior(g), color=GRAY, ls=":", lw=1.5, label="prior")
        _draw_q(ax, prop, g, "proposal q (from panel 1)")
        if self.show_ref.value:
            ax.plot(g, reference(m, a.eps), color=DARK, lw=2, ls="--",
                    label=f"exact ABC posterior, ε={a.eps:g}")
        _region_lines(ax, m)
        row = -0.12 * ymax
        if len(theta):
            keep = slice(max(0, len(theta) - MAX_POINTS), None)
            tk, wk = theta[keep], w[keep]
            sizes = (np.clip(28 * wk / w.mean(), 3, 600) if weighted
                     else np.full(len(tk), 18.0))
            ax.scatter(tk, np.full(len(tk), row), s=sizes, color=BLUE, alpha=0.4, lw=0)
            d = a.draws()
            if d["accepted"][-1]:
                ax.scatter([d["theta"][-1]], [row], s=180, facecolor="none",
                           edgecolor=GREEN, lw=2)
        ax.text(m.high, row, " expensive\n matches", va="center", fontsize=10, color=BLUE,
                clip_on=False)
        ax.axhline(0, color=LIGHT, lw=0.8)
        ax.set_ylim(2.0 * row, ymax)
        ax.set_yticks([v for v in ax.get_yticks() if 0 <= v <= ymax])
        ax.set_xlim(m.low, m.high)
        ax.set_xlabel("θ")
        ax.set_ylabel("density")
        ax.set_title("Parameter axis; below: matches "
                     + ("(dot area ∝ weight)" if weighted else "(equal dots)"), fontsize=13)
        ax.legend(loc="upper left", fontsize=10, frameon=False, ncol=2,
                  bbox_to_anchor=(0, 1.02))

    def _right(self, ax_txt, ax_bar):
        a, m = self.abc, self.model
        S = a.summary()
        rows = [
            ("cheap calls (panel 1)", f"{self.snap['cheap_calls']:,}"),
            ("proposals", f"{S['proposals']:,}"),
            ("  outside the prior", f"{S['outside']:,}"),
            ("expensive calls", f"{S['expensive_calls']:,}"),
            ("expensive matches", f"{S['expensive_matches']:,}"),
            ("acceptance rate", _fmt(S["acc_rate"], ".1%")),
            ("ESS", _fmt(S["ess"], ".1f")),
            ("ESS per expensive call", _fmt(S["ess_per_call"], ".3f")),
        ]
        d = a.draws()
        acc_idx = np.flatnonzero(d["accepted"])
        if len(acc_idx):
            i = acc_idx[-1]
            latest = [("latest match θ", f"{d['theta'][i]:.3f}"),
                      ("   q(θ)", f"{d['q'][i]:.3f}"),
                      ("   w = (1/5) / q(θ)", f"{d['w'][i]:.3f}")]
        else:
            latest = [("latest match θ", DASH), ("   q(θ)", DASH),
                      ("   w = (1/5) / q(θ)", DASH)]
        y = _text_rows(ax_txt, "Diagnostics", rows + latest, step=0.08)
        ax_txt.text(0.0, y - 0.01, f"weights are at most 1/δ = {1 / a.delta:.3g}",
                    transform=ax_txt.transAxes, fontsize=11, va="top", color=GRAY)
        _region_bars(ax_bar, m, [
            (S["raw_shares"], "raw share", dict(color=LIGHT)),
            (S["masses"], "weighted mass", dict(color=BLUE, alpha=0.75)),
            (m.reference_masses(a.eps), "exact posterior",
             dict(facecolor="none", edgecolor=DARK, lw=1.5))],
            "Mass in each mode region")
        tops = np.fmax(np.nan_to_num(S["raw_shares"]),
                       np.fmax(np.nan_to_num(S["masses"]), m.reference_masses(a.eps)))
        for xi, v, top in zip(range(3), S["masses"], tops):
            ax_bar.text(xi, top + 0.02, _fmt(v, ".2f"), ha="center", fontsize=11,
                        color=BLUE, fontweight="bold")

    def _status_html(self):
        a = self.abc
        prop = a.proposal
        S = a.summary()
        if prop.fallback:
            step = ("<b style='color:#b0533c'>Panel 1 has no cheap matches, so q is the "
                    "prior.</b> ")
        elif prop.delta == 1:
            step = "<b>δ = 1: q is the prior, so this is ordinary rejection ABC.</b> "
        else:
            step = f"<b>q = {prop.describe()}</b> (from panel 1). "
        if S["proposals"] == 0:
            step += ("No expensive runs yet. Press <b>+1 proposal</b> to draw θ from q "
                     "and run the true simulator once.")
        else:
            step += (f"{S['expensive_calls']:,} expensive runs, "
                     f"{S['expensive_matches']:,} matches; each match has weight π(θ)/q(θ).")
        return (f"<div style='font-size:17px; line-height:1.45'>{step}"
                f"{self._latest_html()}</div>")

    def _latest_html(self):
        a, m = self.abc, self.model
        d = a.draws()
        n = len(d["theta"])
        if not n:
            return ""
        th, x, q = d["theta"][-1], d["x"][-1], d["q"][-1]
        if not d["inside"][-1]:
            res = "outside the prior: <b>rejected without simulating</b>"
        else:
            ok = bool(d["accepted"][-1])
            res = (f"simulated X = {x:.3f}, |X − x<sub>obs</sub>| = "
                   f"{abs(x - m.x_obs[0]):.3f} vs ε = {a.eps:g}: "
                   + ("<b style='color:#386b94'>accepted</b>" if ok else
                      "<b style='color:#777'>rejected</b> (weight 0)"))
            if ok:
                w = d["w"]
                res += (f"; weight π/q = 0.2 / {q:.3f} = <b>{w[-1]:.3g}</b> "
                        f"(normalized {w[-1] / w.sum():.4f})")
        return (f"<div style='margin-top:6px; padding:6px 10px; background:#f3f1ec'>"
                f"Most recent proposal (#{n}): θ = {th:.3f}, q(θ) = {q:.3f}; {res}.</div>")
