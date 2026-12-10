"""Interactive display for the lecture-28 filtering demonstration.

    from app import ForwardSim, Demo
    sim = ForwardSim()            # simulate forward: Z_0, Z_1, X_1, Z_2, X_2, ...
    Demo(seed=sim.seed)           # filter those same readings
    Demo(fixed=True)              # the temperature stays fixed (sigma_t = 0)

ForwardSim draws the data one value at a time, from a fresh random seed each
time it is created and each time "New data" is pressed (pass seed= to repeat a
trajectory). Demo(seed=sim.seed) filters exactly the readings sim shows.

Demo shows one dataset, three views of it, in order:
    Particle filter  particles: build each new particle by picking one from the
                 previous weighted population, moving it, and weighting it
    Analytic     the Gaussian distribution's center and spread, computed exactly
    Compare      weighted particle histogram against the analytic density

The numbers come from pfilter.py; this file only draws pictures and wires up
buttons. Figures are rendered to PNG and shown in an ipywidgets Image, so the
app works with the ordinary inline matplotlib backend.
"""

import io

import ipywidgets as W
import matplotlib
import matplotlib.patheffects as pe
import numpy as np
from IPython.display import display
from matplotlib.figure import Figure

from pfilter import Model, Run, shuffled_readings, simulate_data, weighted_histogram, \
    weighted_summary

BLUE, ORANGE, DARK, GRAY, LIGHT = "#2f5d8a", "#b3541e", "#1d232b", "#6b7280", "#d9d6cf"

RC = {"font.size": 15, "axes.titlesize": 17, "axes.labelsize": 15,
      "xtick.labelsize": 14, "ytick.labelsize": 14,
      "axes.spines.top": False, "axes.spines.right": False}

# Starting settings (easy to change). Variances are q = sd_q^2 and r = sd_r^2.
DEFAULTS = dict(sd_q=0.6, sd_r=1.2, N=200, T=30, m0=15.0, P0=4.0,
                data_seed=1, filter_seed=1)
N_CHOICES = [50, 200, 2000]
VIEWS = ["Particle filter", "Analytic", "Compare"]
AXIS0 = (7.0, 23.0)                        # temperature axis; widens only to fit what is shown
EDGES = np.arange(-50.0, 80.0001, 0.25)    # fixed histogram bins shared by every N
Z90 = 1.6449                               # central 90%: mean +- 1.645 sd

CLOSING = ("Simulation helped us understand what to compute. The model's mathematical "
           "structure let us compute it analytically, using only two numbers.")

SUBS = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")


def sub(n):
    return str(n).translate(SUBS)


def _png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=90)
    return buf.getvalue()


def _fresh_seed():
    """A new data seed, different on every call (not reproducible by design)."""
    return int(np.random.default_rng().integers(1, 100_000))


def _given_tex(k):
    if k <= 0:
        return "before any readings"
    if k == 1:
        return "given $x_1$"
    if k == 2:
        return "given $x_1, x_2$"
    return f"given $x_1, \\ldots, x_{{{k}}}$"


def _normal(grid, m, v):
    return np.exp(-(grid - m) ** 2 / (2 * v)) / np.sqrt(2 * np.pi * v)


# HTML snippets for the caption equations
I = lambda s: f"<i>{s}</i>"
ZI = lambda k: f"{I('z')}<sub>{k}</sub><sup>({I('i')})</sup>"
WI = f"{I('w')}<sup>({I('i')})</sup>"
PROP = "<span style='font-family:\"STIX Two Math\", \"Cambria Math\", serif'>∝</span>"
XT = f"{I('x')}<sub>{I('t')}</sub>"
SQ = lambda s: f"√{s}"
HALO = [pe.withStroke(linewidth=5, foreground="white")]
# the slides' notation: sigma_t (temperature changes) and sigma_e (measurement error)
SIG_T = f"{I('σ')}<sub>t</sub>"
SIG_E = f"{I('σ')}<sub>e</sub>"
SIG_T2 = f"{SIG_T}<sup>2</sup>"
SIG_E2 = f"{SIG_E}<sup>2</sup>"


class ForwardSim:
    """Simulate the model forward, two clicks per draw: Z_0, Z_1, X_1, Z_2, X_2, ...

    The first click shows the distribution the next value comes from (the
    transition density, drawn at the previous hidden state, or the emission
    density, drawn at the current hidden state); the second click draws from it.
    The values are those of simulate_data with self.seed, so Demo(seed=sim.seed)
    filters exactly this dataset. With seed=None a fresh random seed is used.
    """

    def __init__(self, fixed=False, seed=None, show=True):
        d = DEFAULTS
        self.fixed = fixed
        self.model = Model(q=0.0 if fixed else d["sd_q"] ** 2, r=d["sd_r"] ** 2,
                           m0=d["m0"], P0=d["P0"])
        self.T = d["T"]
        self.seed = _fresh_seed() if seed is None else seed
        # the order of the draws: Z_0, then (Z_t, X_t) for t = 1..T
        self.order = [("Z", 0)] + [(v, t) for t in range(1, self.T + 1) for v in ("Z", "X")]
        # each draw takes two clicks: show its distribution, then draw from it.
        # In fixed mode Z_t = Z_{t-1} is not random, so it takes one click.
        self.steps = [(v, t, stage) for v, t in self.order
                      for stage in (("draw",) if self.fixed and v == "Z" and t > 0
                                    else ("dist", "draw"))]

        def button(label, cb, width="150px", style=""):
            b = W.Button(description=label, button_style=style,
                         layout=W.Layout(width=width, height="44px"))
            b.on_click(cb)
            return b

        self.b_next = button("", lambda _: self.advance(1), "220px", "primary")
        self.b_all = button("Draw to the end", lambda _: self.advance(len(self.steps)), "180px")
        self.b_restart = button("Restart", self.restart)
        self.b_new = button("New data", self.new_data)
        self.readings_only = W.Checkbox(value=False, description="show only the readings",
                                        indent=False, layout=W.Layout(width="240px"))
        self.readings_only.observe(lambda _: self.render(), names="value")
        self.caption = W.HTML()
        self.seed_note = W.HTML()
        self.image = W.Image(format="png", layout=W.Layout(width="100%"))
        css = W.HTML("<style>.pfdemo, .pfdemo .widget-label, .pfdemo button, "
                     ".pfdemo input {font-size: 17px !important;}</style>")
        controls = W.HBox([self.b_next, self.b_all, self.b_restart, self.b_new,
                           self.readings_only, self.seed_note],
                          layout=W.Layout(align_items="center"))
        self.ui = W.VBox([css, self.caption, self.image, controls])
        self.ui.add_class("pfdemo")
        self.restart()
        if show:
            display(self.ui)

    def restart(self, _=None):
        self.z, self.x = simulate_data(self.model, self.T, self.seed)
        self.k = 0                       # number of steps (clicks) taken so far
        self.axis = list(AXIS0)
        self.render()

    def new_data(self, _=None):
        self.seed = _fresh_seed()
        self.restart()

    def advance(self, n):
        self.k = min(self.k + n, len(self.steps))
        self.render()

    # ------------------------------------------------------------- text
    def _texts(self):
        q, r = self.model.q, self.model.r
        if self.k == 0:
            return "Simulate from the model, one draw at a time.", ""
        if self.k == len(self.steps) and self.readings_only.value:
            return "This is all we observe. We will filter these readings.", ""
        v, t, stage = self.steps[self.k - 1]
        Zt = (lambda j: f"{I('Z')}<sub>{j}</sub>")
        # the draw itself appears only on the second click
        got = lambda s: f" &nbsp; → &nbsp; {s}" if stage == "draw" else ""
        if v == "Z" and t == 0:
            return ("The starting temperature is random.",
                    f"{Zt(0)} ~ N(15, 4)" + got(f"{I('z')}<sub>0</sub> = {self.z[0]:.1f}"))
        if v == "Z":
            if self.fixed:
                return ("The temperature stays the same.",
                        f"{Zt(t)} = {Zt(t - 1)} = {self.z[t]:.1f}")
            return ("The actual temperature changes from where it was.",
                    f"{Zt(t)} | {Zt(t - 1)} = {self.z[t - 1]:.1f} &nbsp;~&nbsp; "
                    f"N({self.z[t - 1]:.1f}, {q:.2f})"
                    + got(f"{I('z')}<sub>{t}</sub> = {self.z[t]:.1f}"))
        return ("The thermometer reading adds measurement error to the current temperature.",
                f"{I('X')}<sub>{t}</sub> | {Zt(t)} = {self.z[t]:.1f} &nbsp;~&nbsp; "
                f"N({self.z[t]:.1f}, {r:.2f})"
                + got(f"{I('x')}<sub>{t}</sub> = {self.x[t]:.1f}"))

    # ------------------------------------------------------------- drawing
    def render(self):
        cap, eq = self._texts()
        self.caption.value = (f"<div style='font-size:27px; font-weight:600; margin:8px 0 2px'>"
                              f"{cap}</div><div style='font-size:21px; font-family:serif; "
                              f"min-height:1.4em'>{eq}</div>")
        drawn = [(v, t) for v, t, stage in self.steps[:self.k] if stage == "draw"]
        zt = [t for v, t in drawn if v == "Z"]
        xt = [t for v, t in drawn if v == "X"]
        vals = np.r_[self.z[zt], self.x[xt]]
        if len(vals):
            while vals.min() < self.axis[0]:
                self.axis[0] -= 2
            while vals.max() > self.axis[1]:
                self.axis[1] += 2

        with matplotlib.rc_context(RC):
            fig = Figure(figsize=(14, 6.4), layout="constrained")
            ax = fig.subplots()
            hide = self.readings_only.value
            if zt and not hide:
                ax.plot(zt, self.z[zt], color=DARK, lw=1.5, marker="o", ms=6, zorder=3,
                        label="actual temperature $Z_t$ (hidden)")
            if xt:
                ax.scatter(xt, self.x[xt], marker="D", s=50, color=ORANGE, zorder=4,
                           label="thermometer reading $X_t$")
            if self.k and not (hide and self.k == len(self.steps)):
                self._latest(ax, *self.steps[self.k - 1], hide)
            ax.set_xlim(-0.7, self.T + 1.2)
            ax.set_ylim(*self.axis)
            ax.set_xticks(range(0, self.T + 1, 5))
            ax.set_xlabel("time $t$")
            ax.set_ylabel("°C")
            ax.grid(axis="y", color=LIGHT, lw=0.8)
            if ax.get_legend_handles_labels()[0]:
                ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False,
                          fontsize=14, borderaxespad=0.2)
        self.image.value = _png(fig)

        self.seed_note.value = f"<span style='color:{GRAY}'>seed {self.seed}</span>"
        done = self.k == len(self.steps)
        self.b_next.disabled = self.b_all.disabled = done
        if done:
            self.b_next.description = "Finished"
        else:
            v, t, stage = self.steps[self.k]
            self.b_next.description = (f"Next: draw {v}{sub(t)}" if stage == "draw"
                                       else f"Next: distribution of {v}{sub(t)}")

    def _latest(self, ax, v, t, stage, hide):
        """The current draw's distribution (sideways), and the draw once it is made.

        A transition density Z_t | Z_{t-1} is drawn at time t-1, next to the hidden
        state it depends on; the initial and emission densities are drawn at t.
        """
        if v == "Z" and hide:
            return
        if v == "Z":
            center = self.model.m0 if t == 0 else self.z[t - 1]
            var = self.model.P0 if t == 0 else self.model.q
            anchor = 0 if t == 0 else t - 1
            value, color = self.z[t], DARK
        else:
            center, var, value, color = self.z[t], self.model.r, self.x[t], ORANGE
            anchor = t
            if hide:
                center = None
        if center is not None and var > 0:
            sd = np.sqrt(var)
            g = np.linspace(center - 4 * sd, center + 4 * sd, 200)
            dens = np.exp(-(g - center) ** 2 / (2 * var))
            ax.fill_betweenx(g, anchor, anchor + 0.9 * dens, color=color, alpha=0.15, lw=0,
                             zorder=1)
            ax.plot(anchor + 0.9 * dens, g, color=color, lw=1.5, zorder=2)
        if stage == "dist":
            return
        ax.scatter([t], [value], s=260, facecolor="none", edgecolor=color, lw=2.5, zorder=5)
        near_end = t > self.T - 4          # no room on the right: label above the point
        ann = ax.annotate(f"${'z' if v == 'Z' else 'x'}_{{{t}}}$ = {value:.1f}",
                    (t, value) if near_end else (t + 0.95, value),
                    xytext=(4, 16) if near_end else (8, 0), textcoords="offset points",
                    ha="right" if near_end else "left", va="bottom" if near_end else "center",
                    color=color, fontweight="bold", path_effects=HALO, zorder=6)
        ann.set_in_layout(False)     # keep the plot width fixed as the label moves


class Demo:
    """One dataset, stepped through by simulation, analytically, then compared."""

    def __init__(self, fixed=False, seed=None, show=True):
        """seed: data seed; pass sim.seed to filter the readings a ForwardSim showed."""
        d = DEFAULTS
        self.fixed = fixed
        self.sd_q = 0.0 if fixed else d["sd_q"]
        self.sd_r, self.N = d["sd_r"], d["N"]
        self.data_seed = d["data_seed"] if seed is None else seed
        self.filter_seed = d["filter_seed"]
        self.shuffled = False
        self._build_widgets()
        self.new_data_from_model()
        if show:
            display(self.ui)

    # ------------------------------------------------------------------ widgets
    def _build_widgets(self):
        def button(label, cb, width="150px", style=""):
            b = W.Button(description=label, button_style=style,
                         layout=W.Layout(width=width, height="44px"))
            b.on_click(cb)
            return b

        self.view = W.ToggleButtons(options=VIEWS, value="Particle filter",
                                    style={"button_width": "170px"})
        self.view.observe(self._view_changed, names="value")

        self.b_next = button("", self.next, "340px", "primary")
        self.b_restart = button("Restart", self.restart)
        self.b_new = button("New data", self.new_data)
        self.show_truth = W.Checkbox(value=False, description="show actual temperature",
                                     indent=False, layout=W.Layout(width="240px"))
        self.show_truth.observe(lambda _: self.render(), names="value")

        # Particle filter view: skip ahead within a time step
        self.b_particle = button("Next particle", self.next_particle, "170px")
        self.b_rest = button("Rest of population", self.rest_of_population, "200px")
        self.zoom = W.Checkbox(value=True, description="zoom in on the current time",
                               indent=False, layout=W.Layout(width="260px"))
        self.zoom.observe(lambda _: self.render(), names="value")

        # Analytic view: the spread formula on demand
        self.show_spread = W.Checkbox(value=False, description="show spread formula",
                                      indent=False, layout=W.Layout(width="220px"))
        self.show_spread.observe(lambda _: self.render(), names="value")
        # fixed-temperature demo: every remaining update at once
        self.b_to_end = button("Update to the end", self.to_end, "200px")

        # Compare view
        self.w_N = W.ToggleButtons(options=N_CHOICES, value=self.N, description="particles",
                                   style={"button_width": "70px", "description_width": "70px"})
        self.w_N.observe(self._N_changed, names="value")
        self.b_repeat = button("Repeat particle simulation", self.repeat_particles, "280px")
        self.show_stats = W.Checkbox(value=False, description="show means and spreads",
                                     indent=False, layout=W.Layout(width="240px"))
        self.show_stats.observe(lambda _: self.render(), names="value")
        self.extras = W.HBox(layout=W.Layout(align_items="center", min_height="48px"))

        # settings, closed by default
        lay, style = W.Layout(width="460px"), {"description_width": "210px"}
        self.w_sdq = W.FloatSlider(value=self.sd_q, min=0.1, max=2.0, step=0.1,
                                   description="change between readings, σₜ",
                                   continuous_update=False, readout_format=".1f",
                                   layout=lay, style=style)
        self.w_sdr = W.FloatSlider(value=self.sd_r, min=0.2, max=3.0, step=0.1,
                                   description="thermometer error, σₑ",
                                   continuous_update=False, readout_format=".1f",
                                   layout=lay, style=style)
        self.w_sdq.observe(self._model_changed, names="value")
        self.w_sdr.observe(self._model_changed, names="value")
        self.seed_note = W.HTML()
        rows = ([] if self.fixed else [self.w_sdq]) + [self.w_sdr]
        if self.fixed:
            self.w_order = W.ToggleButtons(options=["original order", "shuffled"],
                                           description="readings",
                                           style={"button_width": "130px"})
            self.w_order.observe(self._order_changed, names="value")
            rows.append(self.w_order)
        rows.append(self.seed_note)
        self.settings = W.Accordion(children=[W.VBox(rows)], selected_index=None)
        self.settings.set_title(0, "Model and simulation settings")

        self.header = W.HTML()
        self.caption = W.HTML()
        self.image = W.Image(format="png", layout=W.Layout(width="100%"))

        css = W.HTML("<style>.pfdemo, .pfdemo .widget-label, .pfdemo button, "
                     ".pfdemo select, .pfdemo input, .pfdemo .widget-readout "
                     "{font-size: 17px !important;}</style>")
        controls = W.HBox([self.b_next, self.b_restart, self.b_new, self.show_truth],
                          layout=W.Layout(align_items="center"))
        self.ui = W.VBox([css, self.view, self.header, self.caption, self.image, controls,
                          self.extras, self.settings])
        self.ui.add_class("pfdemo")

    # ----------------------------------------------------------- state changes
    def model(self):
        return Model(q=self.sd_q ** 2, r=self.sd_r ** 2, m0=DEFAULTS["m0"], P0=DEFAULTS["P0"])

    def new_data_from_model(self):
        self.z_true, x = simulate_data(self.model(), DEFAULTS["T"], self.data_seed)
        self.x_original = x
        self.restart()

    def readings(self):
        return shuffled_readings(self.x_original) if self.shuffled else self.x_original

    def _new_run(self):
        return Run(self.model(), self.N, self.readings(), self.z_true, self.filter_seed)

    def restart(self, _=None):
        """Same readings, same particle randomness, back to the start."""
        self.run = self._new_run()
        self.axis, self.ymax = list(AXIS0), 0.0
        self.closing = False
        self.calc_observed_t = None   # Analytic view: time whose reading is shown, pre-update
        self.render()

    def new_data(self, _=None):
        self.data_seed = _fresh_seed()
        self.new_data_from_model()

    def _replay_particles(self):
        """Rerun the particles on the same readings up to the current point."""
        t, phase = self.run.t, self.run.phase
        self.run = self._new_run()
        self.run.advance_to(t, phase)
        self.render()

    def repeat_particles(self, _=None):
        self.filter_seed += 1
        self._replay_particles()

    def _N_changed(self, _):
        self.N = self.w_N.value
        self._replay_particles()

    def _model_changed(self, _):
        self.sd_q = 0.0 if self.fixed else self.w_sdq.value
        self.sd_r = self.w_sdr.value
        self.new_data_from_model()

    def _order_changed(self, _):
        self.shuffled = self.w_order.value == "shuffled"
        self.restart()

    def _view_changed(self, _):
        # Leaving the Particle filter view partway through building a population:
        # finish it, so the other views see a complete update.
        r = self.run
        if self.view.value != "Particle filter" and r.phase == "predict" and r.reading_seen():
            r.finish_population()
        self.render()

    # ------------------------------------------------------------- stepping
    def _final(self):
        r = self.run
        return r.t == r.T and r.phase == "weight"

    def next(self, _=None):
        r, v = self.run, self.view.value
        if v == "Particle filter":
            r.substep()                       # one stage of one new particle
        elif self._final():
            self.closing = True
        elif v == "Analytic":
            # predict -> observe (reading and likelihood) -> update -> predict ...
            if r.phase == "predict" and not self._calc_observed():
                self.calc_observed_t = r.t       # display only; the filter does not move
            else:
                r.step()
        else:
            r.advance_to(r.t if r.phase == "predict" else r.t + 1, "weight")
        self.render()

    def to_end(self, _=None):
        """Run every remaining update; show the whole series, not the zoom window."""
        self.run.advance_to(self.run.T, "weight")
        self.zoom.value = False      # its observer would render; render once below
        self.render()

    def next_particle(self, _=None):
        self.run.next_particle()
        self.render()

    def rest_of_population(self, _=None):
        self.run.finish_population()
        self.render()

    def _next_label(self):
        r, v = self.run, self.view.value
        if v == "Particle filter":
            if self._final():
                return "Finished", True
            stage = r.pf.stage if r.phase == "predict" else "weight"
            if stage == "weight":             # start the next particle
                if r.phase == "predict":
                    return f"Next: particle {r.pf.k + 2}, pick from previous", False
                return f"Next: t = {r.t + 1}, new reading x{sub(r.t + 1)}", False
            if stage == "ancestor":
                return ("Next: new state" if self.fixed else "Next: transition density"), False
            if stage == "density":
                return "Next: draw new state", False
            return f"Next: weight by x{sub(r.t)}", False
        if self._final():
            return ("Finished", True) if self.closing else ("Next: summary", False)
        if v == "Analytic":
            if r.phase == "predict":
                if self._calc_observed():
                    return "Next: update", False
                return f"Next: observe x{sub(r.t)}", False
            return f"Next: propagate to t = {r.t + 1}", False
        return "Next observation", False

    # ------------------------------------------------------------- display state
    def _update_axis(self):
        """Grow (never shrink) to cover what is on screen; nothing unrevealed."""
        r = self.run
        m, P = r.exact_now()
        vals = [r.pf.z, r.x[1:self._revealed_through() + 1],
                [m - 3.5 * np.sqrt(P), m + 3.5 * np.sqrt(P)]]
        if r.phase != "prior":                 # previous population and new particles so far
            vals += [r.pf.prev_z, r.pf.new_z[:max(r.pf.k + 1, 0)]]
        if self.show_truth.value:
            vals.append(r.z_true[:r.t + 1])
        v = np.concatenate([np.atleast_1d(a) for a in vals])
        while v.min() < self.axis[0]:
            self.axis[0] -= 2
        while v.max() > self.axis[1]:
            self.axis[1] += 2

    def _revealed_through(self):
        """Readings x_1..x_k on screen, k as returned. The Particle filter view shows
        x_t as soon as the time step starts, alongside the previous population;
        the other views show it at the update."""
        r = self.run
        if self.view.value == "Particle filter" and r.phase == "predict":
            return r.t
        if self.view.value == "Analytic" and self._calc_observed():
            return r.t
        return r.revealed_through()

    def _calc_observed(self):
        """Analytic view, between predict and update: reading x_t shown."""
        r = self.run
        return r.phase == "predict" and self.calc_observed_t == r.t

    def _population(self):
        """Weighted particles for the current checkpoint.

        Prediction (Z_t given x_1..x_{t-1}): the new particles before weighting,
        which are equally weighted draws.
        """
        r = self.run
        if r.phase == "weight":
            return r.weighted
        if r.phase == "predict":
            return r.pf.new_z, np.full(r.N, 1 / r.N)
        return r.pf.z, r.pf.w

    # ------------------------------------------------------------- text
    def _texts(self):
        cap, eq, title = self._phase_texts()
        if self.closing:
            return CLOSING, "This analytic solution is called the Kalman filter.", title
        return cap, eq, title

    def _phase_texts(self):
        r, t, v = self.run, self.run.t, self.view.value
        q, rr = self.model().q, self.model().r
        Z = (lambda k: "$\\theta$") if self.fixed else (lambda k: f"$Z_{{{k}}}$")
        given = _given_tex(t - 1 if r.phase == "predict" else t)
        if r.phase == "prior":
            given = _given_tex(0)
        dist = f"{Z(t)} {given}"

        if v == "Particle filter":
            return self._simulation_texts(Z)

        if v == "Analytic":
            if r.phase == "prior":
                cap = ("For this model, the conditional distribution stays Gaussian. "
                       "We only need its center and spread.")
                eq = (f"{I('θ')}" if self.fixed else f"{I('Z')}<sub>0</sub>") + " ~ N(15, 4)"
            elif r.phase == "predict":
                P_prev = r.filt[t - 1][1]
                V = r.pred[t][1]
                cap = ("The temperature does not change, so the distribution stays the same."
                       if self.fixed else
                       "Uncertainty increases because the temperature may have changed.")
                eq = (f"{I('V')} = {I('P')} + {SIG_T2} = {P_prev:.2f} + {q:.2f} = {V:.2f}")
                if self._calc_observed():
                    cap = ("A new reading arrives. Its likelihood shows which temperatures "
                           "make it more likely.")
                    eq = (f"{I('L')}({I('z')}) {PROP} exp[ −({XT} − {I('z')})² / 2{SIG_E2} ],"
                          f" &nbsp; {XT} = {r.x[t]:.1f}")
            else:
                m_pred, V = r.pred[t]
                m, P, k = r.filt[t]
                if self.show_spread.value:
                    cap = "The updated distribution is still Gaussian, and narrower."
                    eq = (f"{I('P')}<sub>new</sub> = {I('V')}{SIG_E2} / ({I('V')} + {SIG_E2}) = "
                          f"{V:.2f} × {rr:.2f} / {V + rr:.2f} = {P:.2f}")
                else:
                    cap = "The updated center lies between the prediction and the reading."
                    eq = ""
            return cap, eq, f"Distribution of {dist}"

        # Compare
        cap = (f"Same readings, two methods: {r.N:,} simulated states, "
               "or one mean and one variance.")
        eq = ""
        return cap, eq, f"Distribution of {dist}"

    def _simulation_texts(self, Z):
        r, t, pf = self.run, self.run.t, self.run.pf
        q, rr = self.model().q, self.model().r
        zj = lambda k: f"{I('z')}<sub>{k}</sub><sup>({I('j')})</sup>"
        if r.phase == "prior":
            return ("Each dot is a possible current temperature.",
                    f"{ZI(0)} ~ N(15, 4)",
                    f"Possible values of {Z(0)} {_given_tex(0)}")
        if r.phase == "weight":
            return ("The weighted population represents the updated distribution.",
                    f"{r.N} new particles, each with weight "
                    f"{WI} {PROP} exp[ −({XT} − {ZI(I('t'))})² / 2{SIG_E2} ]",
                    f"Weighted possible values of {Z(t)} {_given_tex(t)}")
        title = f"Building {Z(t)} {_given_tex(t)}, one particle at a time"
        k, stage = pf.k, pf.stage
        if k < 0:
            return ("A new reading arrives. Build a new population for it, one particle "
                    "at a time, starting from the previous population.",
                    f"{XT} = {r.x[t]:.1f}", title)
        a = pf.anc[k]
        zp, zn = pf.prev_z[a], pf.new_z[k]
        tm1 = f"{I('t')}−1"
        if stage == "ancestor":
            cap = ("Pick a particle from the previous population, "
                   "with probability proportional to its weight.")
            eq = (f"P(pick {I('i')}) = {I('w')}<sub>{tm1}</sub><sup>({I('i')})</sup>"
                  f" &nbsp; → &nbsp; picked {I('z')}<sub>{tm1}</sub> = {zp:.1f}")
        elif stage == "density":
            cap = "The temperature may have changed since the last reading."
            eq = (f"{I('Z')}<sub>{I('t')}</sub> | {I('Z')}<sub>{tm1}</sub> = {zp:.1f}"
                  f" &nbsp;~&nbsp; N({zp:.1f}, {q:.2f})")
        elif stage == "move":
            if self.fixed:
                cap = "The temperature does not change, so the new particle stays where it was."
                eq = f"{zj(I('t'))} = {zp:.1f}"
            else:
                cap = "Draw the new particle's state from the transition density."
                eq = (f"{I('Z')}<sub>{I('t')}</sub> | {I('Z')}<sub>{tm1}</sub> = {zp:.1f}"
                      f" &nbsp;~&nbsp; N({zp:.1f}, {q:.2f}) &nbsp; → &nbsp; "
                      f"{zj(I('t'))} = {zn:.1f}")
        else:
            xt = r.x[t]
            L = np.exp(-(xt - zn) ** 2 / (2 * rr))
            cap = "Weight the new particle by the likelihood of the reading."
            eq = (f"{I('w')}<sup>({I('j')})</sup> {PROP} exp[ −({XT} − {zj(I('t'))})² / 2{SIG_E2} ]"
                  f" = exp[ −({xt:.1f} − {zn:.1f})² / {2 * rr:.2f} ] = {L:.2g}")
        return cap, eq, title

    def _header_html(self):
        r, v = self.run, self.view.value
        clock = "<i>t</i> = 0" if r.t == 0 else f"<i>t</i> = {r.t} of {r.T}"
        if v == "Particle filter":
            steps = [("ancestor", "Pick from previous"), ("density", "Transition density"),
                     ("move", "Draw new state"), ("weight", "Weight")]
            if self.fixed:
                steps = [s_ for s_ in steps if s_[0] != "density"]
            current = r.pf.stage if r.phase == "predict" and r.pf.k >= 0 else None
            if r.phase == "predict":
                clock += (f" &nbsp;·&nbsp; particle {max(r.pf.k, 0) + 1} of {r.N}"
                          if r.pf.k >= 0 else f" &nbsp;·&nbsp; 0 of {r.N} particles")
        elif v == "Analytic":
            steps = [("predict", "Propagate"), ("observe", "Observe"), ("update", "Update")]
            current = ("update" if r.phase == "weight" else
                       "observe" if self._calc_observed() else r.phase)
        else:
            steps, current = [], None
        pills = []
        for key, label in steps:
            on = key == current and not self.closing
            st = (f"background:{DARK}; color:white; font-weight:600; border:2px solid {DARK};"
                  if on else f"color:{GRAY}; border:2px solid {LIGHT};")
            pills.append(f"<span style='{st} padding:3px 14px; border-radius:999px; "
                         f"margin-right:8px'>{'▸ ' if on else ''}{label}</span>")
        return (f"<div style='font-size:20px; display:flex; align-items:center; gap:28px; "
                f"margin-top:6px'><span style='min-width:7em; white-space:nowrap'>{clock}</span>"
                f"<span>{''.join(pills)}</span></div>")

    # ------------------------------------------------------------- rendering
    def render(self):
        v = self.view.value
        self._update_axis()
        cap, eq, title = self._texts()
        self.header.value = self._header_html()
        # the fixed-temperature demo shows no caption or equation line
        self.caption.value = "" if self.fixed else (
            f"<div style='font-size:27px; font-weight:600; margin:8px 0 2px'>"
            f"{cap}</div><div style='font-size:21px; font-family:serif; "
            f"min-height:1.4em'>{eq}</div>")
        self.caption.layout.display = "none" if self.fixed else None
        with matplotlib.rc_context(RC):
            # one panel, time across and temperature up: the current distributions
            # are drawn at their time step, as in the forward simulation
            fig = Figure(figsize=(14, 7.6), layout="constrained")
            {"Particle filter": self._particle_panel, "Analytic": self._calculation_panel,
             "Compare": self._compare_panel}[v](fig.subplots(), title)
        self.image.value = _png(fig)

        self.b_next.description, self.b_next.disabled = self._next_label()
        self.b_particle.disabled = self.b_rest.disabled = self.b_to_end.disabled = self._final()
        to_end = [self.b_to_end] if self.fixed else []   # fixed demo only
        self.extras.children = {"Particle filter": [self.b_particle, self.b_rest] + to_end
                                                   + [self.zoom],
                                "Analytic": to_end + [self.show_spread, self.zoom],
                                "Compare": [self.w_N, self.b_repeat] + to_end
                                           + [self.show_stats, self.zoom]}[v]
        self.seed_note.value = (f"<span style='color:{GRAY}'>data seed {self.data_seed}, "
                                f"particle seed {self.filter_seed}</span>")

    # ---- the small observation-history plot ----------------------------------
    def _readings_panel(self, ax, skip=(), label_current=True):
        """Readings and 90% intervals over time. skip: times whose bars are
        replaced by the distributions drawn at that time."""
        r, v = self.run, self.view.value
        T, done = r.T, self._revealed_through()
        lo, hi = self.axis
        ax.axvspan(r.t - 0.5, r.t + 0.5, color=DARK, alpha=0.07, lw=0)
        both = v == "Compare"
        bar_label = "90% of particle weight"
        calc_label = "analytic 90% interval"
        for k in range(0, done + 1):
            if v != "Analytic" and k in r.particle and k not in skip:
                s = r.particle[k]
                ax.plot([k - 0.15 * both] * 2, [s["lo"], s["hi"]], color=BLUE, alpha=0.3, lw=7,
                        solid_capstyle="butt",
                        label=bar_label)
                bar_label = None
            if v != "Particle filter" and k not in skip:   # analytic central 90% interval
                m, P, _ = r.filt[k]
                h = Z90 * np.sqrt(P)
                ax.plot([k + 0.15 * both] * 2, [m - h, m + h], color=DARK, alpha=0.55,
                        lw=3 if both else 7, solid_capstyle="butt",
                        label=calc_label)
                calc_label = None
        if self.show_truth.value:
            ax.plot(range(r.t + 1), r.z_true[:r.t + 1], color=DARK, lw=2, ls=":",
                    label="actual temperature")
        if done >= 1:
            ks = np.arange(1, done + 1)
            ax.scatter(ks, r.x[ks], marker="D", s=40, color=ORANGE, zorder=3,
                       label="thermometer readings so far")
        if done == r.t and r.t > 0 and label_current:
            xt = r.x[r.t]
            ax.scatter([r.t], [xt], marker="D", s=120, color=ORANGE, zorder=4)
            right = r.t > T - 5
            ax.annotate(f"$x_{{{r.t}}}$ = {xt:.1f}", (r.t, xt),
                        xytext=(0, 14) if right else (14, 0), textcoords="offset points",
                        va="bottom" if right else "center", ha="right" if right else "left",
                        color=ORANGE, fontweight="bold")
        ax.set_xlim(-0.7, T + 0.7)
        ax.set_ylim(lo, hi)
        ax.set_xticks(range(0, T + 1, 5))
        ax.set_xlabel("time $t$")
        ax.set_ylabel("°C")
        ax.grid(axis="y", color=LIGHT, lw=0.8)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4, frameon=False,
                      fontsize=14, borderaxespad=0.2)

    # ---- shared pieces of the large plot ------------------------------------------
    def _time_axes(self, ax, skip):
        """Time across, temperature up: readings and past 90% bars, the zoom
        window, and the legend inside the plot. skip: times drawn in full."""
        r = self.run
        self._readings_panel(ax, skip=skip, label_current=False)
        if self.zoom.value:   # a window of time steps ending just after the current one
            right = max(r.t + 2.2, 8.2)
            ax.set_xticks(range(0, r.T + 1))      # before set_xlim, which it would widen
            ax.set_xlim(right - 8.9, right)
        else:
            ax.set_xlim(-0.7, r.T + 2.3)          # room for sideways curves at t = T
        handles, labels = ax.get_legend_handles_labels()
        if handles:   # inside the plot, so the title has the space above it
            ax.legend(handles, labels, loc="upper left", ncol=3, frameon=True, framealpha=0.9,
                      edgecolor="none", fontsize=13)

    def _side_label(self, ax, x, y, text, color, size=13, ha="left"):
        ax.text(x, y, text, color=color, ha=ha, va="center", fontsize=size,
                fontweight="bold", path_effects=HALO, zorder=8,
                clip_on=True).set_in_layout(False)

    # ---- View 1: simulation ----------------------------------------------------
    def _particle_panel(self, ax, title):
        """Particles on the time axis, temperature vertical (as in ForwardSim).

        The previous weighted population is a column at t-1 and the new one,
        built one particle at a time, a column at t. The transition density is
        drawn sideways from the t-1 column; the likelihood of x_t sideways from t.
        Earlier times keep their 90% bars and readings.
        """
        r, pf, N, t = self.run, self.run.pf, self.run.N, self.run.t
        HALF, DW = 0.25, 0.6                  # column half-width; max sideways density width
        jit = np.random.default_rng(7).uniform(-HALF, HALF, N)        # spacing only
        zoomed = self.zoom.value
        base = float(np.clip((6000 if zoomed else 2000) / N, 3, 40))   # marker area at weight 1/N
        area = lambda w: np.clip(base * len(w) * w, 1.5, 8 * base)    # area ∝ weight
        lo, hi = self.axis
        g = np.linspace(lo, hi, 600)
        building = r.phase == "predict"
        cols = [t] if r.phase == "prior" else [t - 1, t]
        self._time_axes(ax, skip=cols)

        def sideways(x0, center, var, color, lw, ls="-", fill=True, alpha=1.0):
            d = np.exp(-(g - center) ** 2 / (2 * var))
            m = d > 1e-3
            if fill:
                ax.fill_betweenx(g[m], x0, x0 + DW * d[m], color=color, alpha=0.12, lw=0,
                                 zorder=2)
            ax.plot(x0 + DW * d[m], g[m], color=color, lw=lw, ls=ls, alpha=alpha, zorder=4)

        if r.phase == "prior":
            ax.scatter(jit, pf.z, s=area(pf.w), color=BLUE, alpha=0.6, lw=0, zorder=3)
        else:
            # previous population at t-1, area ∝ weight
            ax.scatter(t - 1 + jit, pf.prev_z, s=area(pf.prev_w), color=BLUE, alpha=0.45,
                       lw=0, zorder=3)
            done = N if r.phase == "weight" else pf.done_count()
            if done:
                L = np.exp(pf.new_logw[:done] - np.nanmax(pf.new_logw[:done]))
                ax.scatter(t + jit[:done], pf.new_z[:done], s=area(L / L.sum()), color=BLUE,
                           alpha=0.6, lw=0, zorder=3)
            if r.reading_seen():   # likelihood of the reading, sideways from t
                focus_w = building and pf.stage == "weight"
                sideways(t + HALF + 0.05, r.x[t], r.model.r, ORANGE, 3 if focus_w else 1.8,
                         ls="--", fill=False, alpha=1 if focus_w else 0.6)
                # label beside the curve's peak (which is at x_t)
                lab = f"$x_{{{t}}}$ = {r.x[t]:.1f}" + ("\nlikelihood of\nthis reading"
                                                       if focus_w else "")
                if self.zoom.value:    # zoomed out: too crowded for labels
                    ax.text(t + HALF + 0.05 + DW + 0.05, r.x[t], lab, color=ORANGE,
                            ha="left", va="center", fontsize=13, fontweight="bold",
                            path_effects=HALO, zorder=6, clip_on=True).set_in_layout(False)
            if building and pf.k >= 0:
                k, stage = pf.k, pf.stage
                a = pf.anc[k]
                zp, zn = pf.prev_z[a], pf.new_z[k]
                xa = t - 1 + jit[a]
                ax.scatter([xa], [zp], s=200, facecolor="none", edgecolor=DARK, lw=2.2, zorder=6)
                # from the picked particle toward the new column, at its temperature
                ax.annotate("", xy=(t - HALF - 0.05, zp), xytext=(xa + 0.08, zp),
                            arrowprops=dict(arrowstyle="-|>", color=DARK, lw=1.3, ls="--"),
                            zorder=5)
                if stage in ("density", "move") and r.model.q > 0:
                    sideways(t - 1 + HALF + 0.05, zp, r.model.q, DARK, 1.8)
                    if stage == "density":
                        ax.text(t - 1 + HALF + 0.1, zp + 2.6 * np.sqrt(r.model.q),
                                "transition\ndensity", color=DARK, ha="left", va="bottom",
                                fontsize=13, fontweight="bold", path_effects=HALO, zorder=6)
                if stage in ("move", "weight"):
                    if stage == "weight":
                        L = np.exp(pf.new_logw[:k + 1] - np.nanmax(pf.new_logw[:k + 1]))
                        s_k = area(L / L.sum())[-1]
                    else:
                        s_k = 3 * base
                        ax.scatter([t + jit[k]], [zn], s=s_k, color=DARK, alpha=0.85, lw=0,
                                   zorder=6)
                    ax.scatter([t + jit[k]], [zn], s=max(200, 2.2 * s_k), facecolor="none",
                               edgecolor=DARK, lw=2.2, zorder=7)
        if building and not r.reading_seen():   # reading shown, not yet used
            ax.text(t + HALF + 0.1, r.x[t], f"$x_{{{t}}}$ = {r.x[t]:.1f}", color=ORANGE,
                    ha="left", va="center", fontsize=14, fontweight="bold",
                    path_effects=HALO, zorder=8, clip_on=True).set_in_layout(False)
        if self.fixed:
            zs = pf.z if not building else pf.new_z[:pf.done_count()]
            ax.text(0.99, 0.03, f"{len(np.unique(zs))} distinct value{'s' if len(np.unique(zs)) != 1 else ''} in the newest column",
                    transform=ax.transAxes, ha="right", va="bottom", fontsize=14, zorder=8,
                    path_effects=HALO)
        ax.set_title(title, loc="left")

    # ---- View 2: analytic ----------------------------------------------------------
    def _calculation_panel(self, ax, title):
        """Densities drawn sideways at their time step (time across, temperature up).

        Previous distribution Z_{t-1} | x_1..x_{t-1} at t-1; prediction at t;
        at the update, the updated distribution and the likelihood at t.
        Each density is labelled with the distribution it shows.
        """
        r, t = self.run, self.run.t
        DW = 0.75                                    # widest density, in time units
        lo, hi = self.axis
        g = np.linspace(lo, hi, 800)
        update = r.phase == "weight"

        def cond(s_, g_):
            """Label for the distribution of the state at time s_ given x_1..x_g_."""
            Zs = "\\theta" if self.fixed else f"Z_{{{s_}}}"
            given = {0: "", 1: " \\mid x_1", 2: " \\mid x_1, x_2"}.get(
                g_, f" \\mid x_1, \\ldots, x_{{{g_}}}")
            return f"${Zs}{given}$"

        if r.phase == "prior":
            curves = [(0, *r.filt[0][:2], "main", cond(0, 0))]
            skip = [0]
        else:
            m0, P0, _ = r.filt[t - 1]
            m, V = r.pred[t]
            curves = [(t - 1, m0, P0, "before", cond(t - 1, t - 1))]
            if update:
                m1, P1, k = r.filt[t]
                curves += [(t, m, V, "outline", cond(t, t - 1)),
                           (t, m1, P1, "main", cond(t, t))]
            else:
                curves += [(t, m, V, "main", cond(t, t - 1))]
            skip = [t - 1, t]
        # fixed temperature: earlier times keep their analytic densities, not 90% bars
        past = list(range(0, t - 1)) if (self.fixed and r.phase != "prior") else []
        curves = [(k, *r.filt[k][:2], "past", None) for k in past] + curves
        skip = past + skip
        self._time_axes(ax, skip=skip)

        # width scale only grows (variances do not depend on the readings, so nothing leaks)
        peak = max(1 / np.sqrt(2 * np.pi * c[2]) for c in curves)
        self.ymax = max(self.ymax, peak)
        width = lambda y: DW * y / self.ymax

        for x0, m_, v_, style, label in curves:
            y = _normal(g, m_, v_)
            keep = y > 1e-3 * y.max()
            xs, gs = x0 + width(y[keep]), g[keep]
            if style == "main":
                ax.fill_betweenx(gs, x0, xs, color=BLUE, alpha=0.2, lw=0, zorder=2)
                ax.plot(xs, gs, color=BLUE, lw=2.5, zorder=4)
                col = BLUE
            elif style == "past":
                ax.fill_betweenx(gs, x0, xs, color=GRAY, alpha=0.08, lw=0, zorder=2)
                ax.plot(xs, gs, color=GRAY, lw=1.3, alpha=0.8, zorder=3)
                continue                     # unlabelled
            elif style == "outline":
                ax.plot(xs, gs, color=GRAY, lw=2, ls="--", zorder=3)
                col = GRAY
            else:
                ax.fill_betweenx(gs, x0, xs, color=GRAY, alpha=0.12, lw=0, zorder=2)
                ax.plot(xs, gs, color=GRAY, lw=1.8, zorder=3)
                col = GRAY
            sd = np.sqrt(v_)
            if not self.zoom.value:          # zoomed out: too crowded for labels
                continue
            if update and style == "main":   # updated: beside its peak
                self._side_label(ax, x0 + width(1 / np.sqrt(2 * np.pi * v_)) + 0.05, m_,
                                 label, col, 14)
            else:                            # others: just above the top of the curve
                ax.text(x0, min(m_ + 3.8 * sd, hi - 0.3), label, color=col, ha="left",
                        va="bottom", fontsize=14, fontweight="bold", path_effects=HALO,
                        zorder=8, clip_on=True).set_in_layout(False)

        if update or self._calc_observed():
            xt = r.x[t]
            # likelihood, rescaled to the prediction's width: not a density
            lk = np.exp(-(g - xt) ** 2 / (2 * r.model.r))
            keep = lk > 1e-3
            ax.plot(t + width(1 / np.sqrt(2 * np.pi * V)) * lk[keep], g[keep], color=ORANGE,
                    lw=2.5, ls="--", zorder=3)
            if self.zoom.value and not update:   # labelled when introduced, not at the update
                self._side_label(ax, t + width(1 / np.sqrt(2 * np.pi * V)) + 0.05,
                                 xt + (1 if xt > m else -1) * 1.4 * np.sqrt(r.model.r),
                                 f"likelihood of $x_{{{t}}}$ = {xt:.1f}\n(rescaled)", ORANGE, 12)
        ax.set_title(title, loc="left")

    # ---- View 3: compare ----------------------------------------------------
    def _compare_panel(self, ax, title):
        """At the current time: a sideways weighted histogram of the particles
        with the analytic density over it, and a rug of particle positions."""
        r, t = self.run, self.run.t
        DW = 0.85
        z, w = self._population()
        m, P = r.exact_now()
        self._time_axes(ax, skip=[t])
        top = 1.6 / np.sqrt(2 * np.pi * P)            # widest bar allowed, as a density
        h = np.minimum(weighted_histogram(z, w, EDGES), top)
        x_of = lambda d: t + DW * d / top
        nz = np.flatnonzero(h)
        if len(nz):   # outline only over the occupied bins
            a, b = nz[0], nz[-1] + 1
            ax.fill_betweenx(EDGES[a:b + 1], t, x_of(np.r_[h[a:b], h[b - 1]]), step="post",
                             color=BLUE, alpha=0.35, lw=0, zorder=2)
            ax.stairs(x_of(h[a:b]), EDGES[a:b + 1], baseline=t, orientation="horizontal",
                      color=BLUE, lw=1.0, zorder=3)
        # rug of particle positions, just left of the baseline
        ax.plot([[t - 0.12] * len(z), [t - 0.02] * len(z)], [z, z], color=BLUE, lw=0.6,
                alpha=0.35, zorder=2)
        g = np.linspace(*self.axis, 800)
        y = _normal(g, m, P)
        keep = y > 1e-3 * y.max()
        ax.plot(x_of(y[keep]), g[keep], color=DARK, lw=2.8, zorder=5)
        sd = np.sqrt(P)
        if self.zoom.value:    # zoomed out: too crowded for labels
            self._side_label(ax, x_of(_normal(m + 1.0 * sd, m, P)) + 0.05, m + 1.0 * sd,
                             "analytic", DARK)
            self._side_label(ax, x_of(_normal(m - 1.6 * sd, m, P)) + 0.05, m - 1.6 * sd,
                             f"particles, N = {r.N:,}", BLUE)
        if self.show_stats.value:
            s_ = weighted_summary(z, w)
            ax.text(0.99, 0.03,
                    f"{'':12}{'mean':>7}{'sd':>7}\n"
                    f"{'particles':12}{s_['mean']:7.2f}{np.sqrt(s_['var']):7.2f}\n"
                    f"{'analytic':12}{m:7.2f}{sd:7.2f}",
                    transform=ax.transAxes, ha="right", va="bottom", family="monospace",
                    fontsize=14, zorder=9,
                    bbox=dict(facecolor="white", edgecolor=LIGHT, alpha=0.9))
        ax.set_title(title, loc="left")
        ax.text(1.0, 1.01, "histogram area = 1; bin width 0.25 °C; drawn sideways",
                transform=ax.transAxes, ha="right", va="bottom", color=GRAY, fontsize=12)
