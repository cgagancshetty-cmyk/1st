"""Start from news: find stories as they break, then see what prices did.

python headline_events.py news      collect headlines and find breaking stories
                                    (this step never looks at prices)
python headline_events.py prices    download 1-minute prices for every stock
python headline_events.py events    join them into files for run.py

A story breaks when MIN_SITES different websites have carried it within an hour
and it had not been seen before that hour. Two headlines are the same story when
they share at least 3 main words and 60% of the shorter headline's main words.
Only the first story per company per day counts.
"""
import html
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
import pandas as pd

from gdelt_news import NAMES, read_file
from real_data import OUT, PRE, RAW, STEPS, TICKERS, full_day, minute_bars

MIN_SITES = 3
HOUR = pd.Timedelta("65min")       # four 15-minute files, with some slack
DAYS = pd.bdate_range("2026-12-03", "2026-12-31").difference(
    pd.DatetimeIndex(["2026-12-24", "2026-12-25"]))       # half day, holiday
NY = "America/New_York"
# Headlines need stricter terms where a short name is also an everyday word.
STRICT = dict(GM="general motors",
              F="ford motor|ford recalls?|ford recalling|ford stock|ford shares")
PATTERNS = {k: re.compile(rf"(?<!\w)(?:{STRICT.get(k, v)})(?!\w)")
            for k, v in NAMES.items()}
COMMON = set("""a an and are as at be by for from has have how in is it its new not of
on or our says said that the their this to us was what when who why will with you your
after over more than into about up down out he she his her they stock stocks shares inc
corp company nasdaq nyse news report reports""".split())

# Stories more likely to matter to investors. Fixed before prices were looked at.
BUSINESS = re.compile(r"""\b(deal|contract|sued?|sues|lawsuits?|settle\w*|patent|court
|appeals?|ftc|regulat\w*|antitrust|probes?|indict\w*|fined?|ban|banned|earnings|results
|revenue|profits?|sales|forecast|outlook|guidance|shares|invests?|investment|acqui\w*
|merger|buyout|buyback|billion|layoffs?|jobs|hiring|cuts?|ceo|drug|trial|cds|bond|debt
|hack\w*|cyberattack|stolen|outages?|down)\b""".replace("\n", ""))


def main_words(title, ticker):
    """The words that identify a story, without the company's own name."""
    text = PATTERNS[ticker].sub(" ", html.unescape(title).lower())
    return frozenset(w for w in re.findall(r"[a-z0-9$%.]+", text)
                     if len(w) > 1 and w not in COMMON)


def same_story(a, b):
    shared = len(a & b)
    return shared >= 3 and shared >= 0.6 * min(len(a), len(b))


def headlines(stamp):
    """Headlines in one file that name a company we follow."""
    found = read_file(stamp)
    if found is None:
        return None
    return found[0], [(k, site, title) for title, _, site in found[1]
                      for k, p in PATTERNS.items() if p.search(title.lower())]


def news():
    RAW.mkdir(parents=True, exist_ok=True)
    stamps = [t.tz_convert("UTC") for day in DAYS for t in
              pd.date_range(f"{day:%Y-%m-%d} 07:15", f"{day:%Y-%m-%d} 16:30",
                            freq="15min", tz=NY)]
    with ProcessPoolExecutor(4) as pool:
        files = list(pool.map(headlines, stamps, chunksize=4))
    files = [f for f in files if f]
    print(f"{len(files)} files read, {len(stamps) - len(files)} missing")
    pd.DataFrame({"published": [f[0] for f in files]}).to_csv(
        RAW / "news_files.csv", index=False)
    pd.DataFrame([(when, *row) for when, rows in files for row in rows],
                 columns=["published", "ticker", "site", "title"]).to_csv(
        RAW / "headlines.csv", index=False)
    find_stories()


def first_story(rows, files):
    """First breaking story in `files`: (publish time, its words, headline)."""
    for when in files:
        now = rows[rows["published"] == when]
        recent = rows[(rows["published"] > when - HOUR) & (rows["published"] <= when)]
        if recent["site"].nunique() < MIN_SITES:
            continue
        older = rows.loc[rows["published"] <= when - HOUR, "words"]
        for title, words in zip(now["title"], now["words"]):
            match = recent["words"].map(lambda w: same_story(w, words))
            if recent.loc[match, "site"].nunique() >= MIN_SITES and not any(
                    same_story(w, words) for w in older):
                return when, words, title
    return None


def find_stories():
    files = pd.DatetimeIndex(pd.to_datetime(
        pd.read_csv(RAW / "news_files.csv")["published"], utc=True)).sort_values()
    rows = pd.read_csv(RAW / "headlines.csv", keep_default_na=False)
    rows["published"] = pd.to_datetime(rows["published"], utc=True)
    rows["words"] = [main_words(t, k) for t, k in zip(rows["title"], rows["ticker"])]
    by_ticker = dict(list(rows.groupby("ticker")))
    stories, blocks = [], []
    for day in DAYS:
        # The event needs PRE minutes before it and STEPS after, in market hours.
        first = pd.Timestamp(f"{day:%Y-%m-%d} 10:31", tz=NY)
        last = pd.Timestamp(f"{day:%Y-%m-%d} 14:00", tz=NY)
        today = files[(files > first) & (files <= last)]
        for ticker, mine in by_ticker.items():
            found = first_story(mine, today)
            if not found:
                continue
            when, words, title = found
            # Step 0 is the minute in which the third website was published.
            start = (when - pd.Timedelta("1s")).floor("min")
            name = f"{ticker} {start.tz_convert(NY):%Y-%m-%d %H:%M}"
            hits = mine.loc[mine["words"].map(lambda w: same_story(w, words)),
                            "published"]
            stories.append((name, ticker, start, (hits <= when).sum(), title))
            # The story is new, so its normal level is zero. Everything that led
            # up to step 0 goes into the first block.
            blocks += [(name, end, 0) for end in range(-165, 1, 15)]
            blocks.append((name, 1, (hits <= when).sum()))
            for t in files[files > when]:
                end = int(np.ceil((t - start).total_seconds() / 60))
                if end <= STEPS:
                    blocks.append((name, end, (hits == t).sum()))
    stories = pd.DataFrame(stories, columns=["event", "ticker", "start", "count",
                                             "headline"]).sort_values(["start", "ticker"])
    stories.to_csv(RAW / "stories.csv", index=False)
    pd.DataFrame(blocks, columns=["event", "end_step", "mentions"]).to_csv(
        RAW / "headline_news.csv", index=False)
    print(f"{len(stories)} stories, {stories['ticker'].nunique()} companies, "
          f"{stories['start'].dt.date.nunique()} days")


def prices():
    RAW.mkdir(parents=True, exist_ok=True)
    now = int(time.time())
    with ThreadPoolExecutor(4) as pool:
        bars = dict(zip(TICKERS, pool.map(lambda k: minute_bars(k, now), TICKERS)))
    pd.concat({k: b for k, b in bars.items() if b is not None},
              names=["ticker", "time"]).to_csv(RAW / "minute_prices.csv.gz")


def moves(price, k):
    """Size of the move in the hour before minute k and the two hours after."""
    log = 100 * np.log(price)
    return abs(log[k] - log[k - PRE]), abs(log[k + STEPS - 1] - log[k])


def events():
    stories = pd.read_csv(RAW / "stories.csv")
    bars = pd.read_csv(RAW / "minute_prices.csv.gz")
    bars["time"] = pd.to_datetime(bars["time"], utc=True).dt.tz_convert(NY)
    days = {}
    for (ticker, date), day in bars.groupby(["ticker", bars["time"].dt.date]):
        filled = full_day(day.set_index("time"))
        if filled is not None:
            days[ticker, str(date)] = filled[1]
    busy = set(zip(stories["ticker"], stories["event"].str.split().str[1]))
    out, sizes = [], []
    for name, ticker in zip(stories["event"], stories["ticker"]):
        _, date, clock = name.split(" ")
        price = days.get((ticker, date))
        if price is None:
            continue
        k = int(clock[:2]) * 60 + int(clock[3:]) - 570
        out.append(pd.DataFrame(dict(event=name, step=np.arange(-PRE, STEPS),
                                     mentions=0, price=price[k - PRE:k + STEPS],
                                     group=date)))
        # Same stock, same time of day, on days without a story.
        quiet = [moves(p, k) for (t, d), p in days.items()
                 if t == ticker and (t, d) not in busy]
        if quiet:
            sizes.append((name, date, *moves(price, k), *np.mean(quiet, axis=0)))
    pd.concat(out).to_csv(RAW / "headline_events.csv", index=False)
    print(f"{len(out)} of {len(stories)} stories have full prices")
    sizes = pd.DataFrame(sizes, columns=["event", "day", "before", "after",
                                         "quiet_before", "quiet_after"])
    sizes.to_csv(OUT / "headline_move_sizes.csv", index=False, float_format="%.4f")
    compare(sizes, "All stories")
    text = dict(zip(stories["event"], stories["headline"]))
    compare(sizes[[bool(BUSINESS.search(html.unescape(text[e]).lower()))
                   for e in sizes["event"]]], "Business stories only")
    stories[["event", "count", "headline"]].to_csv(OUT / "news_stories.csv", index=False)


def compare(sizes, title):
    """Are moves bigger than on quiet days? Days are resampled as a whole."""
    print(f"{title}: {len(sizes)}")
    by_day = sizes.groupby("day")[["before", "after", "quiet_before",
                                   "quiet_after"]].sum().to_numpy()
    pick = np.random.default_rng(0).integers(len(by_day), size=(5000, len(by_day)))
    boot = by_day[pick].sum(1)
    for j, label in enumerate(("hour before the story", "two hours after")):
        ratio = by_day[:, j].sum() / by_day[:, j + 2].sum()
        low, high = np.quantile(boot[:, j] / boot[:, j + 2], [0.025, 0.975])
        print(f"  Price move in the {label}: {ratio:.2f}x a quiet day "
              f"(95% range {low:.2f} to {high:.2f})")


if __name__ == "__main__":
    jobs = {"news": news, "prices": prices, "events": events}
    if len(sys.argv) != 2 or sys.argv[1] not in jobs:
        sys.exit(__doc__)
    jobs[sys.argv[1]]()
