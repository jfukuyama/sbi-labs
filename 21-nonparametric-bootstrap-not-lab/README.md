# Lecture 21: Bootstrapping from the empirical distribution

An interactive notebook comparing three sampling distributions of an estimate T(X): the true one (datasets simulated from P), the nonparametric bootstrap (datasets resampled from the observed data), and the parametric bootstrap (datasets simulated from a fitted model). The estimator can be any Python expression in `x` or any function of the data.

## Install

You need Python 3.11 or later. From this folder:

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Run

```sh
.venv/bin/jupyter lab 21-bootstrap-examples.ipynb
```

Run the cells from the top. If you edit `bootmodels.py` or `app.py`, restart the kernel.

## Files

| file | contents |
|---|---|
| `21-bootstrap-examples.ipynb` | the lecture notebook |
| `bootmodels.py` | the true distributions (`TRUTHS`; add your own `Truth`) and the parametric families (normal, gamma, log-polynomial / Lindsey) |
| `app.py` | the widgets and plots: `Observed` (truth, n, family, observed sample) and `Compare` (the three sampling distributions for one estimator) |
| `gfr.txt` | the CASI gfr data (Section 10.4), used for the smoothed-gfr truth |
| `generate_example_figures.R`, `figure/ex-*.png` | the earlier static version of the examples (not used by the slides now) |
