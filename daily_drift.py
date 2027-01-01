"""Do small-company prices keep drifting for days after big news?

python daily_drift.py prices    download 10 years of daily prices
python daily_drift.py find      find news days (prints counts only)
python daily_drift.py test      the test itself
python daily_drift.py path      the average price path, for the write-up chart

RULES, fixed before any drift was measured:
  Companies  the S&P 600 list in data/small_companies.csv
  Returns    daily, minus the return of the whole index (the fund IJR)
  News day   a move over 4x the stock's normal daily noise AND over 3x its
             normal volume (normal = the 60 trading days before), share price at
             least $5, and no other news day in the 60 trading days before
  Trade      at the close 1, 5, 10 or 20 days later, held until day 40
  Learn      on news days before 2022; test on 2022 and later
  Cost       0.40% round trip (the stock plus the index hedge)
  Main test  the price-only model at day 1. The rest is extra detail.
"""
import json
import re
import sys
import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from infodiff.backtest import backtest, summarise
from infodiff.events import Event
from infodiff.model import DiffusionModel
from real_data import OUT, RAW, YAHOO, get

PRE, STEPS, COST, MARKET = 60, 41, 0.40, "IJR"
STARTS = (0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.95, 0.98, 0.995)
SPLIT = pd.Timestamp("2022-01-01")


def company_names():
    table = pd.read_csv(Path(__file__).parent / "data" / "small_companies.csv",
                        keep_default_na=False)
    return dict(zip(table["ticker"], table["name"]))


def daily(ticker):
    try:
        res = json.loads(get(f"{YAHOO}{ticker}?interval=1d&range=10y"))
    except urllib.error.HTTPError as err:
        print(f"  {ticker}: HTTP {err.code}, skipped")
        return None
    res = res["chart"]["result"][0]
    time.sleep(0.1)
    if "timestamp" not in res:
        return None
    q = res["indicators"]
    days = pd.to_datetime(res["timestamp"], unit="s", utc=True).tz_convert(
        "America/New_York").tz_localize(None).normalize()
    return pd.DataFrame(dict(ticker=ticker, date=days, close=q["quote"][0]["close"],
                             adjusted=q["adjclose"][0]["adjclose"],
                             volume=q["quote"][0]["volume"]))


def prices():
    RAW.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        frames = [f for f in pool.map(daily, [MARKET, *company_names()]) if f is not None]
    table = pd.concat(frames).drop_duplicates(["ticker", "date"], keep="first")
    table.to_csv(RAW / "daily_prices.csv.gz", index=False)
    print(f"{table['ticker'].nunique() - 1} companies downloaded")


def news_days():
    table = pd.read_csv(RAW / "daily_prices.csv.gz", parse_dates=["date"],
                        keep_default_na=False, na_values=[""])
    stocks = dict(list(table.groupby("ticker")))
    market = 100 * np.log(stocks.pop(MARKET).set_index("date")["adjusted"]).diff()
    events = []
    for ticker, rows in stocks.items():
        rows = rows.set_index("date").reindex(market.index)
        move = (100 * np.log(rows["adjusted"]).diff() - market).to_numpy()
        volume, close = rows["volume"].to_numpy(float), rows["close"].to_numpy(float)
        last = -PRE - 1
        for t in range(PRE + 1, len(move)):
            before = move[t - PRE:t]
            usual = volume[t - PRE:t].mean()
            if np.isnan(before).any() or not usual > 0 or not close[t] >= 5:
                continue
            sigma = before.std(ddof=1)
            if not (abs(move[t]) > 4 * sigma > 0 and volume[t] > 3 * usual):
                continue
            quiet, last = t - last > PRE, t
            after = slice(t, t + STEPS)
            if not quiet or t + STEPS > len(move) or np.isnan(
                    move[after]).any() or np.isnan(volume[after]).any():
                continue
            when = market.index[t]
            events.append((when, Event(
                f"{ticker} {when:%Y-%m-%d}", 3 * volume[after] / usual, move[after],
                3.0, sigma, f"{when.year}Q{when.quarter}")))
    return sorted(events, key=lambda e: (e[0], e[1].name)), market.index


def split(events, calendar):
    """Training events must be completely over before the test period starts."""
    end = {d: calendar[min(k + STEPS - 1, len(calendar) - 1)]
           for k, d in enumerate(calendar)}
    return ([e for d, e in events if end[d] < SPLIT], [e for d, e in events if d >= SPLIT])


def find():
    events, calendar = news_days()
    train, test = split(events, calendar)
    print(f"{len(events)} news days: {len(train)} to learn from, {len(test)} to test on")
    print(pd.Series([d.year for d, _ in events]).value_counts().sort_index().to_dict())


def signed(events):
    """Average drift in the direction of the first jump, day 1 close to day 40."""
    drift = np.array([np.sign(e.returns[0]) * e.returns[2:].sum() for e in events])
    _, group = np.unique([e.group for e in events], return_inverse=True)
    total, size = np.bincount(group, drift), np.bincount(group)
    pick = np.random.default_rng(0).integers(size.size, size=(5000, size.size))
    low, high = np.quantile(total[pick].sum(1) / size[pick].sum(1), [0.025, 0.975])
    return f"{drift.mean():+.2f}% (95% range {low:+.2f} to {high:+.2f})"


def test():
    from run import plot_skill
    events, calendar = news_days()
    train, late = split(events, calendar)
    print(f"{len(train)} news days to learn from, {len(late)} to test on, cost {COST}%")
    print(f"Average first-day jump: {np.mean([abs(e.returns[0]) for e in late]):.1f}%")
    print(f"Drift in the jump's direction, before costs: {signed(train)} before 2022, "
          f"{signed(late)} from 2022")
    tables = {}
    for name, use in (("price only", False), ("price + volume", True)):
        model = DiffusionModel(steps=STEPS, use_mentions=use, starts=STARTS,
                               first_step=True).fit(train)
        trades = backtest(model, late, times=(1, 5, 10, 20), cost=COST)
        table = summarise(trades, train, late, cost=COST, first=0)
        print(f"\n{name}\n{table.round(3).to_string(index=False)}")
        slug = re.sub(r"\W+", "_", name)
        table.to_csv(OUT / f"daily_drift_{slug}.csv", index=False, float_format="%.4f")
        tables[f"Daily drift, {name}"] = table
    plot_skill(tables, "5_daily_drift.png")


def path():
    """Average price path from 2022 on. Falls are flipped, so up = same direction.

    low/high: 95% range for the change since the day 1 close.
    """
    events, calendar = news_days()
    _, late = split(events, calendar)
    moves = np.array([np.sign(e.returns[0]) * e.returns for e in late]).cumsum(1)
    since = moves - moves[:, [1]]
    _, group = np.unique([e.group for e in late], return_inverse=True)
    size = np.bincount(group)
    total = np.array([np.bincount(group, c) for c in since.T]).T
    pick = np.random.default_rng(0).integers(size.size, size=(5000, size.size))
    boot = total[pick].sum(1) / size[pick].sum(1)[:, None]
    low, high = moves[:, 1].mean() + np.quantile(boot, [0.025, 0.975], axis=0)
    table = pd.DataFrame(dict(day=range(STEPS), change=moves.mean(0), low=low, high=high))
    table.to_csv(OUT / "daily_drift_path.csv", index=False, float_format="%.2f")
    print(len(late), "news days\n", table.round(2).to_string(index=False))


if __name__ == "__main__":
    jobs = {"prices": prices, "find": find, "test": test, "path": path}
    if len(sys.argv) != 2 or sys.argv[1] not in jobs:
        sys.exit(__doc__)
    jobs[sys.argv[1]]()
