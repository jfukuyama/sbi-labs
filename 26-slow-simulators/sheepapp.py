"""Interactive display for the lecture-26 lazy-ABC sheep demonstration.

    from sheepapp import SheepExplorer, SheepDemo
    SheepExplorer()   # first panel: simulate outings at chosen beta
    SheepDemo()       # lazy ABC

The model, pilot, continuation rule and sampler live in lazysheep.py; this file
only draws pictures and wires up buttons. It needs nothing but lazysheep.py.
"""

import io

import ipywidgets as W
import matplotlib
import numpy as np
from IPython.display import display
from matplotlib.figure import Figure
from matplotlib.patches import Circle

from lazysheep import (BETA_MAX, F_CHECK, FIX_TIMES, H0, N_PILOT, N_REF, N_VAL, PATCH,
                       T_CHECK, T_END, LazyABC, Setup)

BLUE, ORANGE, GREEN = "#386b94", "#d98032", "#528c73"
GRAY, DARK, LIGHT = "#777777", "#333333", "#c4c4c4"
RC = {"font.size": 13, "axes.titlesize": 14, "axes.labelsize": 14,
      "axes.spines.top": False, "axes.spines.right": False}
DASH = "–"
BATCHES = (100, 1_000, 10_000)
BETA_BINS = np.linspace(0, BETA_MAX, 21)
XLIM, YLIM = (-19, 19), (-17, 26.5)            # first panel: the whole pasture
MAP_XLIM, MAP_YLIM = (-15.5, 12.5), (-16.5, 11.5)  # lazy-ABC map: where the action is
CHECK = f"t = {T_CHECK:g}"


def _png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=90)
    return buf.getvalue()


def _fmt(v, spec):
    return DASH if v is None or not np.isfinite(v) else format(v, spec)


class SheepDemo:
    """Controls and plots for lazy ABC on one sheep."""

    def __init__(self, show=True, eps=3.0, seed=1):
        self.setup = Setup(eps)
        self._build_widgets(eps, seed)
        self.reset()
        if show:
            display(self.ui)

    # ------------------------------------------------------------------ widgets
    def _build_widgets(self, eps, seed):
        style = {"description_width": "initial"}
        self.eps_w = W.BoundedFloatText(value=eps, min=0.5, max=8, step=0.5,
                                        description="tolerance ε",
                                        layout=W.Layout(width="180px"), style=style)
        self.seed_w = W.IntText(value=seed, description="seed",
                                layout=W.Layout(width="150px"), style=style)
        self.seed_w.observe(lambda _: self.reset(), names="value")
        self.eps_w.observe(self._eps_changed, names="value")

        def button(label, cb, width="160px", style=""):
            b = W.Button(description=label, layout=W.Layout(width=width, height="38px"),
                         button_style=style)
            b.on_click(cb)
            return b

        self.b_reset = button("Reset", self.reset, "100px", style="warning")
        self.b_start = button("Start outing", lambda _: self._act("start"))
        self.b_decide = button("Decide and finish", lambda _: self._act("decide"),
                               "170px", style="info")
        self.b_batch = button("+ batch of", lambda _: self._act("batch"), "110px")
        self.batch = W.Dropdown(options=[(f"{b:,}", b) for b in BATCHES], value=100,
                                layout=W.Layout(width="100px"))

        self.hist_view = W.ToggleButtons(options=["raw", "weighted"], value="raw")
        self.show_ref = W.Checkbox(value=False, description="show ordinary-ABC reference",
                                   indent=False, layout=W.Layout(width="240px"))
        for wid in (self.hist_view, self.show_ref):
            wid.observe(lambda _: self.render(), names="value")

        self.image = W.Image(format="png", layout=W.Layout(width="100%"))
        self.status = W.HTML(layout=W.Layout(width="100%"))
        css = W.HTML("<style>.sheepabc, .sheepabc .widget-label, .sheepabc button, "
                     ".sheepabc select, .sheepabc input, .sheepabc .widget-readout "
                     "{font-size: 15px !important;}</style>")
        lab = lambda t: W.HTML(f"<b>{t}</b>&nbsp;")
        self.ui = W.VBox([
            css,
            W.HBox([self.eps_w, self.seed_w]),
            W.HBox([self.b_reset, self.b_start, self.b_decide, self.b_batch, self.batch]),
            W.HBox([lab("histogram:"), self.hist_view]),
            W.HBox([self.show_ref], layout=W.Layout(padding="0 0 0 8px")),
            self.image, self.status])
        self.ui.add_class("sheepabc")

    # ----------------------------------------------------------- control logic
    def _eps_changed(self, _=None):
        self.setup.set_eps(self.eps_w.value)     # refit the rule, re-threshold the reference
        self.reset()

    def reset(self, _=None):
        """Clear the interactive run. The observed sheep, pilot and rule are kept."""
        s = self.setup
        self.abc = LazyABC(s.eps, s.policy, seed=self.seed_w.value, fixes=s.fixes)
        h, _ = np.histogram(s.ref_beta, BETA_BINS, density=True)
        self.ymax = 1.5 * h.max()
        self.last = None
        self.render()

    def _act(self, kind):
        a = self.abc
        if kind == "start":
            if a.current is None:
                self.last = a.start()
        elif kind == "decide":
            if a.current is None:
                a.start()
            self.last = a.decide()
        else:
            a.run(self.batch.value)
            self.last = a.last
        self.render()

    # ------------------------------------------------------------- rendering
    def render(self):
        with matplotlib.rc_context(RC):
            fig = Figure(figsize=(15, 9.2), layout="constrained")
            gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1], height_ratios=[1.15, 1])
            self._map(fig.add_subplot(gs[:, 0]))
            self._posterior(fig.add_subplot(gs[0, 1]))
            self._diagnostics(fig.add_subplot(gs[1, 1]))
        self.image.value = _png(fig)
        self.status.value = self._status_html()
        paused = self.abc.current is not None
        self.b_start.disabled = paused

    def _map(self, ax):
        s, a = self.setup, self.abc
        _pasture(ax, f"The pasture (each outing: speed 1 for {T_END:g} time units)",
                 rings=False)
        ax.set_xlim(*MAP_XLIM)
        ax.set_ylim(*MAP_YLIM)
        ax.annotate(f"patch, {PATCH[1]:g} north of the start", xy=(0, MAP_YLIM[1]),
                    xytext=(0, MAP_YLIM[1] - 2.6), ha="center", va="top", color=GREEN,
                    fontsize=11, arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=1.5))
        _fix_targets(ax, s.fixes, s.eps)

        # recent runs, faint
        last_i = self.last["i"] if self.last is not None else -1
        for path, i in a.paths[:-1] if a.paths and a.paths[-1][1] == last_i else a.paths:
            row = {k: a.rows[k][i] for k in ("continued", "match")}
            if not row["continued"]:
                leg = path[path[:, 0] <= T_CHECK + 1e-9]
                ax.plot(leg[:, 1], leg[:, 2], color=GRAY, lw=0.8, alpha=0.45, ls=":")
                ax.scatter(leg[-1, 1], leg[-1, 2], marker="x", s=18, color=GRAY,
                           alpha=0.6)
            else:
                ax.plot(path[:, 1], path[:, 2], color=BLUE if row["match"] else GRAY,
                        lw=1.0 if row["match"] else 0.8,
                        alpha=0.55 if row["match"] else 0.35)

        # the current / latest run
        r = a.current if a.current is not None else self.last
        if r is not None:
            p = np.array(r["path"])
            leg = p[p[:, 0] <= T_CHECK + 1e-9]
            ax.plot(leg[:, 1], leg[:, 2], color=GREEN, lw=3, zorder=7,
                    label=f"current outing, first leg (to {CHECK})")
            xc, yc, hc, _ = r["state"]
            self._arrow(ax, xc, yc, hc, GREEN)
            if r["phase"] == "paused":
                # is a match still possible? known at the checkpoint, before any coin
                ax.text(xc + 0.8, yc - 0.8,
                        "cannot match:\ntoo far from a fix" if r["certain"]
                        else "can still match",
                        color=DARK if r["certain"] else GREEN, fontsize=12,
                        fontweight="bold", va="top", zorder=9)
            if r["phase"] == "done":
                if r["continued"]:
                    rest = p[p[:, 0] >= T_CHECK - 1e-9]
                    col = BLUE if r["match"] else DARK
                    ax.plot(rest[:, 1], rest[:, 2], color=col, lw=3, zorder=7,
                            label="the rest of the outing")
                    _mark_fix_times(ax, p, col, size=110)
                    ax.text(rest[-1, 1] + 0.7, rest[-1, 2] + 0.7,
                            "match" if r["match"] else "miss",
                            color=col, fontsize=13, fontweight="bold", zorder=9)
                else:
                    ax.scatter([xc], [yc], marker="X", s=200, color=DARK, zorder=9)
                    ax.text(xc + 0.8, yc - 0.8,
                            "stopped: too far away" if r["certain"] else "stopped due to coin",
                            color=DARK, fontsize=12, fontweight="bold", va="top")
        ax.legend(loc="lower left", fontsize=10.5, frameon=False)

    @staticmethod
    def _arrow(ax, x, y, h, col):
        ax.annotate("", xy=(x + 2.6 * np.cos(h), y + 2.6 * np.sin(h)), xytext=(x, y),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=2.5,
                                    mutation_scale=22), zorder=8)

    def _posterior(self, ax):
        s, a = self.setup, self.abc
        arr = a.arrays()
        weighted = self.hist_view.value == "weighted"
        m = arr["match"]
        bins, vals, ymax = BETA_BINS, arr["beta"], self.ymax
        if m.any():
            h, _ = np.histogram(vals[m], bins,
                                weights=arr["w"][m] if weighted else None, density=True)
            ax.stairs(h, bins, fill=True, color=BLUE, alpha=0.35,
                      label=(f"{m.sum():,} matches, weighted by 1/c" if weighted else
                             f"{m.sum():,} matches, raw (equal weights)"))
            if h.max() > ymax:
                ax.text(bins[-1], ymax, "histogram\noff scale ↑", fontsize=10, color=BLUE,
                        ha="right", va="top")
        ax.plot([0, BETA_MAX], [1 / BETA_MAX] * 2, color=GRAY, ls=":", lw=1.5,
                label="prior")
        if self.show_ref.value:
            ref = s.ref_beta
            h, _ = np.histogram(ref, bins, density=True)
            ax.stairs(h, bins, color=DARK, lw=2, ls="--",
                      label=f"ordinary-ABC reference (Monte Carlo: {len(ref):,} "
                            f"matches of {N_REF:,})")
        ax.set_xlim(bins[0], bins[-1])
        ax.set_ylim(0, ymax)
        ax.set_ylabel("density")
        ax.set_xlabel("attraction β")
        ax.set_title(f"Posterior for β given the two GPS fixes, ε = {s.eps:g}")
        ax.legend(loc="upper right", fontsize=10, frameon=False)

    def _diagnostics(self, ax):
        s, a = self.setup, self.abc
        S = a.summary()
        ax.axis("off")
        pol = s.policy
        lines = [
            ("outings started", f"{S['starts']:,}"),
            (f"stopped at {CHECK}: could not match", f"{S['certain_stops']:,}"),
            (f"stopped at {CHECK}: the coin said stop", f"{S['coin_stops']:,}"),
            ("completed", f"{S['completed']:,}"),
            ("matches", f"{S['matches']:,}"),
            ("ESS", _fmt(S["ess"], ".1f")),
            ("equivalent full outings simulated", f"{S['work']:,.1f}"),
            ("ESS per equivalent full outing", _fmt(S["ess_per_work"], ".3f")),
            ("ordinary ABC, expected per full outing", f"{s.ref_rate:.3f}"),
        ]
        ax.set_title(f"Diagnostics (an outing stopped at {CHECK} counts {F_CHECK:g})",
                     fontsize=14, loc="left")
        y = 0.97
        for lab, val in lines:
            ax.text(0.0, y, lab, transform=ax.transAxes, fontsize=12.5, va="top")
            ax.text(1.0, y, val, transform=ax.transAxes, fontsize=12.5, va="top",
                    ha="right", fontweight="bold")
            y -= 0.087
        lam = "always continue" if np.isinf(pol.lam) else f"λ = {pol.lam:.2f}"
        rule = (f"rule: c = 0 if it cannot match; else c = min(1, max(0.1, λ√p̂)),\n"
                f"{lam}, chosen on {N_VAL:,} validation outings. Predicted ESS per full outing on validation:\n"
                f"tuned rule {s.policy.score:.3f}; stopping only the impossible runs "
                f"{s.policy.score_certain_only:.3f}; ordinary ABC "
                f"{s.policy.score_ordinary:.3f}")
        ax.text(0.0, y - 0.02, rule + f"\npilot cost, not counted above: {s.pilot_cost:,} "
                f"full outings ({N_PILOT:,} pilot + {N_VAL:,} validation)",
                transform=ax.transAxes, fontsize=10.5, va="top", color=GRAY)

    def _status_html(self):
        a = self.abc
        r = a.current if a.current is not None else self.last
        if r is None:
            body = ("Press <b>Start outing</b> to draw β from the prior and walk a "
                    f"simulated sheep to the checkpoint, {CHECK}.")
            return f"<div style='font-size:17px; line-height:1.45'>{body}</div>"
        head = (f"<b>Outing #{r['i'] + 1}</b>: proposed β = <b>{r['beta']:.2f}</b>. "
                f"At {CHECK}: {_where_html(r['slack1'], r['align1'])}.")
        if r["certain"]:
            head += ("<br>It is too far from a fix to get within ε of it in time: "
                     "it <b>cannot match</b>, so c = <b>0</b>.")
        else:
            head += (f"<br>Estimated chance of matching: p̂ = <b>{r['p_hat']:.3f}</b>. "
                     f"&nbsp; Chosen chance of continuing: c = <b>{r['c']:.3f}</b>.")
        if r["phase"] == "paused":
            tail = ("<b>Now that you've seen the first leg, would you spend the "
                    "computation to finish it?</b> Press <b>Decide and finish</b> to flip "
                    "the coin.")
        elif not r["continued"]:
            tail = ("Stopped" + (" (no coin needed)" if r["certain"] else
                                 ": the coin said <b>stop</b>") +
                    ". The rest of the outing was never simulated; this outing has weight 0.")
        else:
            dist = (f"At t = {FIX_TIMES[0]:g} it was {r['d1']:.2f} from fix 1; at "
                    f"t = {FIX_TIMES[1]:g}, {r['d2']:.2f} from fix 2")
            if r["match"]:
                tail = (f"The coin said <b>continue</b>. {dist}: both &lt; ε, "
                        f"<b style='color:#386b94'>match</b>, weight 1/c = <b>{r['w']:.2f}</b>.")
            else:
                tail = (f"The coin said <b>continue</b>. "
                        f"{dist}: not both &lt; ε, <b style='color:#777'>miss</b>, weight 0.")
        return (f"<div style='font-size:17px; line-height:1.45'>{head}"
                f"<div style='margin-top:6px; padding:6px 10px; background:#f3f1ec'>"
                f"{tail}</div></div>")


def _where_html(slack1, align1):
    left = FIX_TIMES[0] - T_CHECK
    return (f"{left - slack1:.2f} from fix 1 (with {left:g} time units to go), heading "
            f"toward it {align1:.2f} (cosine of the angle; 1 = straight at it)")


def _fix_targets(ax, fixes, eps, label=True):
    """The two observed GPS fixes and the eps discs a simulated sheep must hit."""
    for (x, y), t in zip(fixes, FIX_TIMES):
        ax.add_patch(Circle((x, y), eps, color=ORANGE, alpha=0.16, lw=0))
        ax.add_patch(Circle((x, y), eps, fill=False, color=ORANGE, lw=1, ls="--"))
        ax.text(x + 0.5, y + 0.45, f"t = {t:g}", color=ORANGE, fontsize=11,
                fontweight="bold", zorder=10)
    ax.scatter(fixes[:, 0], fixes[:, 1], s=70, color=ORANGE, zorder=9, edgecolor="white",
               lw=1, label=(f"observed GPS fixes; to match, be within ε = {eps:g} of both"
                            if label else None))


def _mark_fix_times(ax, path, col, size=70):
    """Positions on a finished path at the two fix times."""
    for t, marker in zip(FIX_TIMES, ("o", "s")):
        x, y = np.interp(t, path[:, 0], path[:, 1]), np.interp(t, path[:, 0], path[:, 2])
        ax.scatter([x], [y], s=size, marker=marker, color=col, zorder=8,
                   edgecolor="white", lw=1.5)


# ---------------------------------------------------------------------------
# First panel: what does the model do?
# ---------------------------------------------------------------------------

def _pasture(ax, title, rings=True):
    """Patch, start and fixed axes, shared by both panels."""
    px, py = PATCH
    ax.add_patch(Circle(PATCH, 1.0, color="#7fb069", alpha=0.9, lw=0))
    ax.text(px, py - 1.6, "patch", ha="center", va="top", color=GREEN, fontsize=12)
    if rings:
        for r in (8, 16, 24, 32):
            ax.add_patch(Circle(PATCH, r, fill=False, color=LIGHT, lw=0.8, ls=":"))
            ax.text(px + r * np.cos(np.radians(-60)), py + r * np.sin(np.radians(-60)),
                    f"{r}", color=GRAY, fontsize=9, ha="left", va="top")
    ax.annotate("", xy=(2.4 * np.cos(H0), 2.4 * np.sin(H0)), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color=DARK, lw=1.5))
    ax.scatter([0], [0], s=60, color=DARK, zorder=5)
    ax.text(0.6, 0.5, "start", ha="left", va="bottom", fontsize=11)
    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    ax.set_aspect("equal")
    ax.set_xlabel("east")
    ax.set_ylabel("north")
    ax.set_title(title)


class SheepExplorer:
    """Simulate sheep outings at chosen values of beta and look at their paths.

    The k-th sheep since the panel was created uses the random stream [SEED, 7, k],
    so a fresh notebook shows the same sheep; Clear does not restart the stream.
    """

    MAX_DRAWN = 300
    SEED = 1

    def __init__(self, show=True, beta=4.0):
        import lazysheep as L
        self.L = L
        self.obs = L.observed_track()
        self.count = 0
        style = {"description_width": "initial"}
        self.beta_w = W.BoundedFloatText(value=beta, min=0, max=BETA_MAX, step=1,
                                         description="attraction β",
                                         layout=W.Layout(width="190px"), style=style)

        def button(label, cb, width="150px", style=""):
            b = W.Button(description=label, layout=W.Layout(width=width, height="38px"),
                         button_style=style)
            b.on_click(cb)
            return b

        self.b_clear = button("Clear", self.clear, "90px", style="warning")
        self.b_one = button("+1 sheep", lambda _: self.add(self.beta_w.value), "120px")
        self.show_obs = W.Checkbox(value=False, description="show the observed sheep's GPS fixes",
                                   indent=False, layout=W.Layout(width="300px"))
        self.show_fixes = W.Checkbox(value=True, description="mark turns on the latest sheep",
                                     indent=False, layout=W.Layout(width="270px"))
        for wid in (self.show_obs, self.show_fixes):
            wid.observe(lambda _: self.render(), names="value")
        self.image = W.Image(format="png", layout=W.Layout(width="70%"))
        self.status = W.HTML(layout=W.Layout(width="100%"))
        css = W.HTML("<style>.sheepabc, .sheepabc .widget-label, .sheepabc button, "
                     ".sheepabc input {font-size: 15px !important;}</style>")
        self.ui = W.VBox([css,
                          W.HBox([self.beta_w, self.b_one, self.b_clear]),
                          W.HBox([self.show_obs, self.show_fixes]),
                          self.image, self.status])
        self.ui.add_class("sheepabc")
        self.clear()
        if show:
            display(self.ui)

    def clear(self, _=None):
        self.sheep = []          # dicts: beta, path, turns, at (positions at the fix times)
        self.render()

    def add(self, beta):
        L = self.L
        rng = np.random.default_rng([self.SEED, 7, self.count])
        self.count += 1
        path = L.full_path(rng, beta)
        turns = path[1:-1]                    # vertices strictly inside (0, 16) are turns
        self.sheep.append(dict(beta=float(beta), path=path, turns=turns,
                               at=L.gps_fixes(path)[:, 1:]))
        self.render()

    # -- rendering --------------------------------------------------------------
    def render(self):
        from matplotlib import colormaps
        from matplotlib.colors import Normalize
        cmap, normb = colormaps["viridis"], Normalize(0, BETA_MAX)
        with matplotlib.rc_context(RC):
            fig = Figure(figsize=(10.5, 10.2), layout="constrained")
            ax = fig.add_subplot()
            n = len(self.sheep)
            _pasture(ax, f"Simulated outings ({n} sheep; dotted circles: distance to the patch)")
            for sh in self.sheep[-self.MAX_DRAWN:-1]:
                p = sh["path"]
                ax.plot(p[:, 1], p[:, 2], color=cmap(normb(sh["beta"])), lw=1.1, alpha=0.6)
            if n:
                sh = self.sheep[-1]
                p = sh["path"]
                col = cmap(normb(sh["beta"]))
                ax.plot(p[:, 1], p[:, 2], color="white", lw=5.5, zorder=6)
                ax.plot(p[:, 1], p[:, 2], color=col, lw=3, zorder=7, label="latest sheep")
                if self.show_fixes.value and len(sh["turns"]):
                    ax.scatter(sh["turns"][:, 1], sh["turns"][:, 2], s=28, color="white",
                               edgecolor=DARK, lw=1.2, zorder=8, label="turns")
                for (x, y), t, mk in zip(sh["at"], FIX_TIMES, ("o", "s")):
                    ax.scatter([x], [y], marker=mk, s=80, color=col, edgecolor=DARK, zorder=9,
                               label=f"latest sheep at t = {t:g}")
            if self.show_obs.value:
                f = self.obs["fixes"]
                ax.scatter(f[:, 1], f[:, 2], s=70, color=ORANGE, zorder=9, edgecolor="white",
                           label="observed sheep's GPS fixes")
                for t, x, y in f:
                    ax.text(x + 0.5, y + 0.45, f"t = {t:g}", color=ORANGE, fontsize=11,
                            fontweight="bold", zorder=10)
            sm = matplotlib.cm.ScalarMappable(norm=normb, cmap=cmap)
            fig.colorbar(sm, ax=ax, shrink=0.6, pad=0.01, label="β")
            if n or self.show_obs.value:
                ax.legend(loc="upper left", fontsize=10.5, frameon=False)
        self.image.value = _png(fig)
        self.status.value = self._status_html()

    def _status_html(self):
        if not self.sheep:
            body = (f"Choose β and press <b>+1 sheep</b>. Each sheep starts facing south, "
                    f"away from the patch, and walks for {T_END:g} time units at speed 1, "
                    "turning at exponential waiting times (mean 2).")
        else:
            s = self.sheep[-1]
            (x8, y8), (x16, y16) = s["at"]
            d = np.hypot(PATCH[0] - x16, PATCH[1] - y16)
            body = (f"<b>Latest sheep</b>: β = {s['beta']:g}, {len(s['turns'])} "
                    f"chances to turn. Position at t = {FIX_TIMES[0]:g}: ({x8:.1f}, {y8:.1f}); "
                    f"at t = {FIX_TIMES[1]:g}: ({x16:.1f}, {y16:.1f}), {d:.1f} from the "
                    "patch (it started 24 away).")
        return f"<div style='font-size:17px; line-height:1.45'>{body}</div>"
