# Lecture 28: sequential updates

One interactive notebook, **`28-particle-filter.ipynb`**: simulating from a hidden Markov model, then filtering it with a particle filter and with the exact (Kalman filter) solution.

## Install

You need Python 3.11 or later. From this folder:

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Run

```sh
.venv/bin/jupyter lab 28-particle-filter.ipynb
```

Run the cells from the top. Once the packages are installed, no internet connection is needed.

## Files

| file | contents |
|---|---|
| `28-particle-filter.ipynb` | the notebook |
| `app.py` | the widgets and plots: `ForwardSim` (simulating from the model) and `Demo` (filtering) |
| `pfilter.py` | the model, the particle filter and the exact solution |
