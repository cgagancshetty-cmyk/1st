"""Count real news articles about each stock event, using GDELT.

python gdelt_news.py     reads  data/raw/stock_events.csv
                         writes data/raw/stock_news.csv (event, end_step, mentions)

GDELT publishes a file of newly found articles every 15 minutes. An article
counts if the company is in its title or its list of organisations. Each
file is used only from the moment it was really published.
"""
import io
import re
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor
from email.utils import parsedate_to_datetime

import numpy as np
import pandas as pd

from real_data import RAW, STEPS, TICKERS

BUCKET = "https://storage.googleapis.com/data.gdeltproject.org/gdeltv2/"
BEFORE = 180     # minutes before the event used to measure the normal level

# Search terms, fixed before seeing results. Names that are also everyday words
# (Snap, Target, Gap ...) use a longer form, which misses some articles.
NAMES = dict(
    AAPL="apple inc|apple", MSFT="microsoft", NVDA="nvidia", AMZN="amazon",
    META="meta platforms|facebook|instagram", GOOGL="google|alphabet inc",
    TSLA="tesla", AMD="advanced micro devices|amd", NFLX="netflix", INTC="intel",
    MU="micron|micron technology", QCOM="qualcomm", AVGO="broadcom",
    CRM="salesforce", ORCL="oracle", ADBE="adobe", PYPL="paypal", SHOP="shopify",
    UBER="uber", ABNB="airbnb", COIN="coinbase", HOOD="robinhood",
    SOFI="sofi technologies|sofi", PLTR="palantir", SNAP="snapchat|snap inc",
    PINS="pinterest", ROKU="roku", RBLX="roblox", DKNG="draftkings", RIVN="rivian",
    NIO="nio inc|nio stock|nio shares", LCID="lucid motors|lucid group", F="ford motor|ford",
    GM="general motors|gm", BA="boeing", DIS="disney", NKE="nike", SBUX="starbucks",
    MCD="mcdonald'?s|mcdonalds", WMT="walmart", TGT="target corp|target corporation",
    COST="costco", JPM="jpmorgan|jp morgan|jpmorgan chase", BAC="bank of america",
    GS="goldman sachs|goldman", C="citigroup|citibank|citi", XOM="exxon|exxonmobil|exxon mobil",
    CVX="chevron", PFE="pfizer", MRNA="moderna", LLY="eli lilly",
    UNH="unitedhealth|unitedhealthcare|united ?health ?group", JNJ="johnson ?(?:&|and|&amp;) ?johnson",
    CVNA="carvana", UPST="upstart holdings", AFRM="affirm holdings",
    MARA="mara holdings|marathon digital", RIOT="riot platforms|riot blockchain",
    GME="gamestop", AMC="amc entertainment|amc theat(?:re|er)s", PLUG="plug power",
    ENPH="enphase", FSLR="first solar", CHWY="chewy", ETSY="etsy", W="wayfair",
    DASH="doordash", SMCI="super micro|supermicro", ARM="arm holdings", IONQ="ionq",
    RKLB="rocket lab", JOBY="joby", HIMS="hims (?:&|and|&amp;) hers|hims",
    CELH="celsius holdings", ELF="elf beauty|e\\.l\\.f\\.? beauty|e\\.l\\.f\\.? cosmetics",
    DUOL="duolingo", NET="cloudflare", CRWD="crowdstrike", SNOW="snowflake",
    DDOG="datadog", ZS="zscaler", OKTA="okta", TWLO="twilio",
    U="unity software|unity technologies", PATH="uipath",
    AI="c3 ?\\.? ?ai", SOUN="soundhound")
if set(NAMES) != set(TICKERS):
    raise RuntimeError(f"NAMES and TICKERS differ: {set(NAMES) ^ set(TICKERS)}")
PATTERNS = {k: re.compile(rf"(?<!\w)(?:{v})(?!\w)") for k, v in NAMES.items()}
TITLE = re.compile(r"<PAGE_TITLE>(.*?)</PAGE_TITLE>")


def read_file(stamp):
    """Return (publish time, [(title, organisations, website)]), None if missing."""
    for attempt in range(3):
        try:
            with urllib.request.urlopen(
                    f"{BUCKET}{stamp:%Y%m%d%H%M}00.gkg.csv.zip", timeout=60) as r:
                body, when = r.read(), r.headers["Last-Modified"]
            break
        except urllib.error.HTTPError as err:
            if err.code == 404:
                return None
            if attempt == 2:
                raise
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            if attempt == 2:
                raise
        time.sleep(3 * (attempt + 1))
    published = pd.Timestamp(parsedate_to_datetime(when))
    if abs(published - stamp) > pd.Timedelta("1h"):
        raise RuntimeError(f"{stamp}: publish time {published} can't be trusted")
    articles, seen = [], set()
    with zipfile.ZipFile(io.BytesIO(body)) as z:
        text = z.read(z.namelist()[0]).decode("utf-8", "replace")
    for line in text.split("\n"):
        cells = line.split("\t")
        if len(cells) < 27 or cells[4] in seen:      # cells[4] is the address
            continue
        seen.add(cells[4])
        title = TITLE.search(cells[26])
        articles.append((title[1].strip() if title else "", cells[13], cells[3]))
    return published, articles


def count_file(stamp):
    """Return (publish time, {ticker: articles}) for one file, None if missing."""
    found = read_file(stamp)
    if found is None:
        return None
    words = [f"{title} ; {orgs}".lower() for title, orgs, _ in found[1]]
    return found[0], {k: sum(bool(p.search(w)) for w in words)
                      for k, p in PATTERNS.items()}


def main():
    names = pd.read_csv(RAW / "stock_events.csv", usecols=["event"])["event"].unique()
    events = []
    for name in names:
        ticker, when = name.split(" ", 1)
        events.append((name, ticker, pd.Timestamp(when, tz="America/New_York")
                       .tz_convert("UTC")))
    stamps = set()
    for _, _, start in events:
        # One extra file first, so the earliest kept block has a known start.
        stamps.update(pd.date_range(
            (start - pd.Timedelta(minutes=BEFORE + 15)).floor("15min"),
            start + pd.Timedelta(minutes=STEPS + 30), freq="15min"))
    stamps = sorted(stamps)
    with ProcessPoolExecutor(4) as pool:
        files = list(pool.map(count_file, stamps, chunksize=4))
    missing = sum(f is None for f in files)
    files = sorted((f for f in files if f), key=lambda f: f[0])
    rows = []
    for name, ticker, start in events:
        for published, counts in files:
            end = int(np.ceil((published - start).total_seconds() / 60))
            if -BEFORE <= end <= STEPS:
                rows.append((name, end, counts[ticker]))
    frame = pd.DataFrame(rows, columns=["event", "end_step", "mentions"])
    frame.to_csv(RAW / "stock_news.csv", index=False)
    print(f"{len(files)} files read, {missing} missing")
    after = frame[frame["end_step"] > 0].groupby("event")["mentions"].agg(["sum", "mean"])
    before = frame[frame["end_step"] <= 0].groupby("event")["mentions"].mean()
    print(f"Events with no articles in the two hours after: "
          f"{(after['sum'] == 0).sum()} of {len(names)}")
    print(f"Articles per 15 minutes, average event: {before.mean():.2f} before, "
          f"{after['mean'].mean():.2f} after")
    print(f"Events with more coverage after than before: "
          f"{(after['mean'] > before).sum()} of {len(names)}")


if __name__ == "__main__":
    main()
