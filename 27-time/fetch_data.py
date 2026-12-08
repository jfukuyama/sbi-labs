"""Download and cache the gold and Bitcoin price data used in Lecture 27.

Run once (needs internet):   .venv/bin/python fetch_data.py
After that the notebook reads only the cached files in data/.

Sources (fixed historical window 2019-01-01 .. 2024-12-31):

* Bitcoin: FRED series CBBTCUSD, "Coinbase Bitcoin", USD per BTC, daily,
  7 days a week.  https://fred.stlouisfed.org/series/CBBTCUSD
  CSV endpoint: https://fred.stlouisfed.org/graph/fredgraph.csv?id=CBBTCUSD

* Gold: Yahoo Finance symbol GC=F, COMEX gold futures (continuous front
  month), daily close, USD per troy ounce, exchange trading days only.
  https://finance.yahoo.com/quote/GC=F
  JSON endpoint: https://query1.finance.yahoo.com/v8/finance/chart/GC=F
  (Unofficial endpoint.  A continuous front-month series contains small
  jumps at contract rolls; that is fine for a motivating picture.)

Nothing is filled in or interpolated here: the raw daily observations are
saved as downloaded (dates with missing values are dropped and counted).
"""

import csv
import datetime as dt
import io
import json
import pathlib
import urllib.request

START = "2019-01-01"
END = "2024-12-31"
HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE / "data"

FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=CBBTCUSD"
YAHOO_URL = ("https://query1.finance.yahoo.com/v8/finance/chart/GC=F"
             "?period1={p1}&period2={p2}&interval=1d")


def _get(url, ua="curl/8.4.0"):
    req = urllib.request.Request(url, headers={"User-Agent": ua})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read().decode("utf-8")


def fetch_bitcoin():
    text = _get(FRED_URL)
    rows, dropped = [], 0
    for rec in csv.DictReader(io.StringIO(text)):
        d = rec["observation_date"]
        if not (START <= d <= END):
            continue
        v = rec["CBBTCUSD"].strip()
        if v in ("", "."):
            dropped += 1
            continue
        rows.append((d, float(v)))
    return rows, dropped


def fetch_gold():
    p1 = int(dt.datetime.fromisoformat(START).replace(tzinfo=dt.timezone.utc).timestamp())
    p2 = int((dt.datetime.fromisoformat(END) + dt.timedelta(days=1))
             .replace(tzinfo=dt.timezone.utc).timestamp())
    js = json.loads(_get(YAHOO_URL.format(p1=p1, p2=p2), ua="Mozilla/5.0"))
    res = js["chart"]["result"][0]
    tz = dt.timezone(dt.timedelta(seconds=res["meta"]["gmtoffset"]))
    closes = res["indicators"]["quote"][0]["close"]
    rows, dropped = [], 0
    for ts, c in zip(res["timestamp"], closes):
        d = dt.datetime.fromtimestamp(ts, tz).date().isoformat()
        if not (START <= d <= END):
            continue
        if c is None:
            dropped += 1
            continue
        rows.append((d, round(float(c), 4)))
    return rows, dropped


def write(rows, path, col):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date", col])
        w.writerows(rows)


def main():
    DATA.mkdir(exist_ok=True)
    btc, btc_drop = fetch_bitcoin()
    gold, gold_drop = fetch_gold()
    write(btc, DATA / "bitcoin_daily_usd.csv", "btc_usd")
    write(gold, DATA / "gold_daily_usd_per_oz.csv", "gold_usd_per_oz")
    meta = {
        "retrieved": dt.date.today().isoformat(),
        "window": [START, END],
        "bitcoin": {"source": "FRED CBBTCUSD (Coinbase Bitcoin)",
                    "url": FRED_URL,
                    "units": "USD per BTC", "frequency": "daily, 7 days/week",
                    "n_obs": len(btc), "missing_values_dropped": btc_drop,
                    "first": btc[0][0], "last": btc[-1][0]},
        "gold": {"source": "Yahoo Finance GC=F (COMEX gold futures, continuous front month), daily close",
                 "url": YAHOO_URL.split("?")[0],
                 "units": "USD per troy ounce", "frequency": "exchange trading days",
                 "n_obs": len(gold), "missing_values_dropped": gold_drop,
                 "first": gold[0][0], "last": gold[-1][0]},
    }
    with open(DATA / "SOURCES.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
