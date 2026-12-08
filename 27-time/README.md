# Lecture 27: a tiny bit of time series

One demonstration notebook, **`27-time-series.ipynb`**, using weekly gold and Bitcoin prices (2019–2024).

## Install

You need Python 3.11 or later. From this folder:

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Run

```sh
.venv/bin/jupyter lab 27-time-series.ipynb
```

The whole notebook runs in well under a minute. Figures are also saved to `figures/`, which the notebook creates.

## Data

`data/` holds cached daily prices, so the notebook runs offline. `fetch_data.py` re-downloads them (internet needed):

* `data/gold_daily_usd_per_oz.csv`: COMEX gold futures `GC=F` (continuous front month) from Yahoo Finance, daily close, USD per troy oz, trading days only.
* `data/bitcoin_daily_usd.csv`: FRED `CBBTCUSD` (Coinbase), USD per BTC, daily.
* `data/SOURCES.json`: URLs, retrieval date, window 2019-01-01 to 2024-12-31, counts.

The notebook builds weekly series from these: weeks ending Friday, the last daily observation in each week, complete weeks only, no filling.

## Files

| file | contents |
|---|---|
| `27-time-series.ipynb` | the notebook |
| `tsdemo.py` | data loading, AR(1) simulators, SMM summaries and the `SMM` class (general optimiser plus a fast exact solver), parametric bootstrap, Monte Carlo null distributions, forecasting |
| `fetch_data.py` | downloads and caches the price data |
