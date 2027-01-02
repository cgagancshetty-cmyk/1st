"""Real-data tests.

python real_data.py higgs    how the Higgs boson news spread on Twitter (2012)
python real_data.py stocks   download 1-minute prices and find news-like shocks
                             then: python run.py --csv data/raw/stock_events.csv
"""
import gzip
import io
import json
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from infodiff.epidemic import heard_curves

RAW = Path(__file__).parent / "data" / "raw"
OUT = Path(__file__).parent / "results"
HIGGS = "https://snap.stanford.edu/data/higgs-activity_time.txt.gz"
YAHOO = "https://query1.finance.yahoo.com/v8/finance/chart/"
# Chosen before looking at any result: large, mid-size and volatile US stocks.
TICKERS = """AAPL MSFT NVDA AMZN META GOOGL TSLA AMD NFLX INTC MU QCOM AVGO CRM ORCL
ADBE PYPL SHOP UBER ABNB COIN HOOD SOFI PLTR SNAP PINS ROKU RBLX DKNG RIVN LCID NIO
F GM BA DIS NKE SBUX MCD WMT TGT COST JPM BAC GS C XOM CVX PFE MRNA LLY UNH JNJ
CVNA UPST AFRM MARA RIOT GME AMC PLUG ENPH FSLR CHWY ETSY W DASH SMCI ARM IONQ
RKLB JOBY HIMS CELH ELF DUOL NET CRWD SNOW DDOG ZS OKTA TWLO U PATH AI SOUN""".split()
PRE, STEPS = 60, 120


def get(url, tries=3):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as err:
            if err.code not in (429, 500, 502, 503) or k == tries - 1:
                raise
            time.sleep(5 * (k + 1))


def higgs():
    """Forecast how many people will join in, from only the first hours."""
    RAW.mkdir(parents=True, exist_ok=True)
    path = RAW / "higgs.txt.gz"
    if not path.exists():
        path.write_bytes(get(HIGGS))
    rows = pd.read_csv(io.BytesIO(gzip.decompress(path.read_bytes())), sep=" ",
                       names=["user", "other", "time", "kind"])
    first = rows.groupby("user")["time"].min()
    start = pd.Timestamp("2012-07-04 07:00", tz="UTC").timestamp()  # CERN seminar
    hour = ((first - start) // 3600).astype(int)
    hours = int((rows["time"].max() - start) // 3600)     # full hours only
    new = np.bincount(hour[(hour >= 0) & (hour < hours)], minlength=hours)
    total = new.sum()
    print(f"{total:,} people first joined in the {hours} hours after the seminar began")

    def curve(q):
        beta, gamma, i0, size = np.exp(q)
        return size * np.diff(heard_curves([beta], [gamma], [i0], hours)[0], prepend=0)

    table = []
    for seen in (6, 12, 24, 48):
        best = min((least_squares(
            lambda q: np.sqrt(curve(q)[:seen]) - np.sqrt(new[:seen]),
            np.log([b, g, i, 2 * new[:seen].sum()]),
            bounds=(np.log([1e-3, 1e-4, 1e-5, 1e3]), np.log([5, 5, 0.5, 1e7])))
            for b in (0.2, 0.8) for g in (0.02, 0.2) for i in (0.01, 0.1)),
            key=lambda f: f.cost)
        so_far = new[:seen].sum()
        guess = so_far + curve(best.x)[seen:].sum()
        table.append(dict(hours_seen=seen, people_so_far=so_far,
                          forecast_total=round(guess), actual_total=total,
                          error_pct=100 * (guess / total - 1),
                          no_growth_error_pct=100 * (so_far / total - 1)))
    table = pd.DataFrame(table)
    print(table.round(1).to_string(index=False))
    table.to_csv(OUT / "real_higgs_spread.csv", index=False, float_format="%.1f")


def minute_bars(ticker, now):
    """About 28 days of 1-minute bars (Yahoo allows roughly 7 days per call)."""
    parts = []
    for k in range(4):
        end = now - k * 7 * 86400
        url = f"{YAHOO}{ticker}?interval=1m&period1={end - 7 * 86400 + 60}&period2={end}"
        try:
            res = json.loads(get(url))["chart"]["result"][0]
        except urllib.error.HTTPError as err:
            print(f"  {ticker} week -{k}: HTTP {err.code}, skipped")
            continue
        if "timestamp" in res:
            q = res["indicators"]["quote"][0]
            parts.append(pd.DataFrame(dict(price=q["close"], volume=q["volume"]),
                                      index=res["timestamp"]))
        time.sleep(0.2)
    if not parts:
        return None
    bars = pd.concat(parts)
    bars.index = pd.to_datetime(bars.index, unit="s", utc=True).tz_convert(
        "America/New_York")
    return bars[~bars.index.duplicated()].sort_index()


def full_day(day, max_missing=20):
    """Price and volume for all 390 trading minutes, or None if too patchy."""
    grid = pd.date_range(day.index[0].normalize() + pd.Timedelta("9h30min"),
                         periods=390, freq="min")
    day = day.reindex(grid)
    if day["price"].isna().sum() > max_missing or np.isnan(day["price"].iloc[0]):
        return None                                  # half days, thin trading
    price, volume = day["price"].ffill().to_numpy(), day["volume"].fillna(0).to_numpy()
    return grid, price, volume


def first_shock(day):
    """First minute with a price jump over 6x normal noise AND 5x volume.

    Uses only the hour before it, so it could be spotted live.
    """
    filled = full_day(day)
    if filled is None:
        return None
    grid, price, volume = filled
    ret = np.diff(np.log(price), prepend=np.log(price[0]))
    for t in range(PRE + 1, 390 - STEPS + 1):
        sigma, usual = ret[t - PRE:t].std(), volume[t - PRE:t].mean()
        if sigma > 0 and abs(ret[t]) > 6 * sigma and volume[t] > 5 * usual > 0:
            part = slice(t - PRE, t + STEPS)
            # Volume stands in for mentions, rescaled to 3 per step before news.
            return grid[t], price[part], 3 * volume[part] / usual
    return None


def stocks():
    RAW.mkdir(parents=True, exist_ok=True)
    now, found = int(time.time()), []
    with ThreadPoolExecutor(4) as pool:
        downloads = list(pool.map(lambda k: minute_bars(k, now), TICKERS))
    for ticker, bars in zip(TICKERS, downloads):
        if bars is None:
            continue
        for _, day in bars.groupby(bars.index.date):
            hit = first_shock(day)
            if hit:
                found.append((hit[0], ticker, hit[1], hit[2]))
    found.sort(key=lambda f: f[:2])
    frame = pd.concat([pd.DataFrame(dict(
        event=f"{k} {when:%Y-%m-%d %H:%M}", step=np.arange(-PRE, STEPS),
        mentions=m, price=p, group=f"{when:%Y-%m-%d}"))
        for when, k, p, m in found])
    frame.to_csv(RAW / "stock_events.csv", index=False)
    days = frame["group"].unique()
    print(f"{len(found)} shocks on {len(days)} days, {days[0]} to {days[-1]}")


if __name__ == "__main__":
    jobs = {"higgs": higgs, "stocks": stocks}
    if len(sys.argv) != 2 or sys.argv[1] not in jobs:
        sys.exit(__doc__)
    jobs[sys.argv[1]]()
