"""Predict how far REAL posts will spread, from their first minutes.

Data: 166,076 Twitter posts from October 2011 and the time of every retweet for
seven days (Stanford SNAP, "SEISMIC", Zhao and others 2015).

python real_spread.py data    download (300 MB) and count retweets per step
python real_spread.py dev     try the method on early posts only
python real_spread.py test    the real test, on later posts (about 5 minutes)
python real_spread.py examples  save 9 random test posts for the website

The rules:
  learn  posts from before day 1.6
  tune   posts from day 1.6 to day 2 (corrects guesses that run high or low)
  test   posts from day 9 on. Every learning post had finished its seven days
         by then, so nothing from the future can leak in.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from infodiff.model import DiffusionModel

HERE = Path(__file__).parent
RAW = HERE / "data" / "raw"
OUT = HERE / "results"
SITE = "https://snap.stanford.edu/seismic/"
AGES = {"5 min": 300, "15 min": 900, "30 min": 1800, "1 hour": 3600,
        "3 hours": 10800, "6 hours": 21600}
WEEK, STEPS = 7 * 86400, 120
LEARN, TUNE, TEST = (0, 1.6), (1.6, 2), (9, 99)
BASE = 0.01
TRUST = 0.5        # chosen with `dev`, before any test post was opened


def data():
    """Save retweets per step for every post. Steps are short at first, long later."""
    import urllib.request
    folder = RAW / "seismic"
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("index.csv", "data.csv"):
        if not (folder / name).exists():
            urllib.request.urlretrieve(SITE + name, folder / name)
    index = pd.read_csv(folder / "index.csv")
    when = pd.read_csv(folder / "data.csv", usecols=[0], dtype=np.int32).to_numpy()[:, 0]
    size = (index.end_ind - index.start_ind + 1).to_numpy()
    post = np.repeat(np.arange(len(index)), size)
    row = np.concatenate([np.arange(a - 1, b) for a, b in
                          zip(index.start_ind, index.end_ind)])
    when = when[row]
    again = np.ones(len(row), bool)
    again[np.r_[0, np.cumsum(size)[:-1]]] = False        # drop the post itself
    post, when = post[again], when[again]
    # The clock: each step is the time in which a typical LEARNING post collects
    # about 1/120 of its retweets, so quiet nights and long tails don't dominate.
    day = index.post_time_day.to_numpy()
    mine = (day[post] >= LEARN[0]) & (day[post] < LEARN[1])
    share = 1.0 / np.bincount(post, minlength=len(index))[post[mine]]
    order = np.argsort(when[mine])
    done = np.cumsum(share[order]) / share.sum()
    ends = when[mine][order][np.searchsorted(done, np.arange(1, STEPS) / STEPS)]
    ends = np.r_[ends, WEEK].astype(float)
    for age in AGES.values():                            # ages must end a step
        ends[np.argmin(np.abs(np.log(ends / age)))] = age
    ends = np.unique(ends)
    step = np.searchsorted(ends, when)                   # a step includes its end
    ok = step < len(ends)
    counts = np.bincount(post[ok] * len(ends) + step[ok],
                         minlength=len(index) * len(ends)).reshape(len(index), -1)
    np.savez_compressed(RAW / "spread_counts.npz", counts=counts.astype(np.int32),
                        ends=ends, day=day)
    print(f"{len(index):,} posts, {counts.sum():,} retweets, {len(ends)} steps")


def load(days):
    d = np.load(RAW / "spread_counts.npz")
    keep = (d["day"] >= days[0]) & (d["day"] < days[1])
    return d["counts"][keep].astype(np.float32), d["ends"], d["day"][keep]


class SpreadModel:
    """The project's own curves and averaging, with retweets as the mentions.

    There is no price here. The unknowns are the spreading curve and the size of
    the eventual audience; both are averaged over, weighted by how well they fit.
    """

    def __init__(self, steps, sizes=24):
        m = DiffusionModel(steps=steps, scales=(50, 50000),
                           starts=(0.002, 0.006, 0.02, 0.05, 0.1, 0.2, 0.35))
        self.heard = m.heard
        scale = np.geomspace(50, 50000, sizes)
        self.mu = (BASE + scale[None, :, None] * m.new[:, None, :]
                   ).reshape(-1, steps).astype(np.float32)
        self.total = (scale[None, :] * m.heard[:, -1:]).ravel()
        left = m.heard[:, -1:] - m.heard
        self.left = (scale[None, :, None] * left[:, None, :]).reshape(-1, steps)
        self.prior = np.full(len(self.mu), -np.log(len(self.mu)), np.float32)
        self.r, self.trust, self.levels = 2.0, 1.0, {}

    def belief(self, counts, t, r=None, trust=1.0):
        """Weight of every (curve, size) pair given steps 0..t, for many posts.

        trust < 1 counts the evidence for less. Real retweets come in bursts, so
        120 steps hold less information than 120 separate facts would.
        """
        r, mu = r or self.r, self.mu[:, :t + 1]
        score = counts[:, :t + 1] @ (np.log(mu) - np.log(r + mu)).T
        score -= r * np.log1p(mu / r).sum(1)
        score = trust * score + self.prior
        top = score.max(1, keepdims=True)
        w = np.exp(score - top)
        total = w.sum(1, keepdims=True)
        return w / total, np.log(total[:, 0]) + top[:, 0]

    def fit(self, counts, rounds=12):
        from scipy.special import gammaln
        last, flat = counts.shape[1] - 1, 1.0 / len(self.prior)
        some = counts[:1500]
        fits = []
        for r in (0.5, 1.0, 2.0, 4.0, 8.0):
            constant = (gammaln(some + r) - gammaln(r)).sum()
            fits.append((self.belief(some, last, r)[1].sum() + constant, r))
        self.r = max(fits)[1]
        for _ in range(rounds):
            w = sum(self.belief(c, last)[0].sum(0) for c in chunks(counts))
            self.prior = np.log(0.9 * w / len(counts) + 0.1 * flat).astype(np.float32)
        return self

    def _ranked(self, counts, t):
        order = np.argsort(self.left[:, t])
        for c in chunks(counts):
            w = self.belief(c, t, trust=self.trust)[0][:, order]
            yield c, self.left[order, t], np.cumsum(w, axis=1)

    def tune(self, counts, times):
        """Find which of the model's own percentiles really hold 10/50/90%."""
        for t in times:
            seen = []
            for c, left, cum in self._ranked(counts, t):
                at = np.searchsorted(left, c[:, t + 1:].sum(1))
                below = cum[np.arange(len(c)), np.minimum(at, len(left) - 1)]
                seen.append(below)
            self.levels[t] = np.quantile(np.concatenate(seen), (0.1, 0.5, 0.9))
        return self

    def forecast(self, counts, t):
        """Final number of retweets: low, middle and high guess (80% range)."""
        out = []
        for c, left, cum in self._ranked(counts, t):
            out.append(np.stack([left[np.minimum((cum < q).sum(1), len(left) - 1)]
                                 for q in self.levels.get(t, (0.1, 0.5, 0.9))], 1))
        return counts[:, :t + 1].sum(1)[:, None] + np.concatenate(out)


def chunks(a, n=1000):
    return (a[k:k + n] for k in range(0, len(a), n))


def usual_growth(learn, other, t):
    """Simple rival: every post grows by the usual factor for its age."""
    now = learn[:, :t + 1].sum(1)
    factor = np.median(learn.sum(1)[now > 0] / now[now > 0])
    return other[:, :t + 1].sum(1) * factor


def regression(learn, other, t):
    """Strong rival: regression on the whole history so far, in logs."""
    def table(c):
        at = np.unique(np.linspace(0, t, 12).astype(int))
        x = np.log1p(np.cumsum(c[:, :t + 1], axis=1)[:, at])
        return np.column_stack([np.ones(len(c)), x, x[:, -1:] ** 2])
    now = learn[:, :t + 1].sum(1)
    x, y = table(learn), np.log1p(learn.sum(1) - now)
    fit = np.linalg.solve(x.T @ x + 1e-2 * np.eye(x.shape[1]), x.T @ y)
    return other[:, :t + 1].sum(1) + np.maximum(np.expm1(table(other) @ fit), 0)


def miss(guess, final):
    return 100 * np.abs(guess / final - 1)


def compare(past, other, ends, model):
    final, rows = other.sum(1), []
    for name, age in AGES.items():
        t = int(np.flatnonzero(ends == age)[0])
        now = other[:, :t + 1].sum(1)
        low, mid, high = model.forecast(other, t).T
        rows.append({
            "seen": name, "share_out": 100 * np.median(now / final),
            "model": np.median(miss(mid, final)),
            "regression": np.median(miss(regression(past, other, t), final)),
            "usual_growth": np.median(miss(usual_growth(past, other, t), final)),
            "no_growth": np.median(miss(now, final)),
            "bias": 100 * np.median(mid / final - 1),
            "in_range": 100 * np.mean((final >= low) & (final <= high))})
    return pd.DataFrame(rows)


def dev():
    """Everything here uses posts from before day 2 only."""
    learn, ends, _ = load(LEARN)
    tune, _, _ = load(TUNE)
    half = len(tune) // 2
    print(f"{len(learn)} learning posts, {len(tune)} tuning posts")
    times = [int(np.flatnonzero(ends == a)[0]) for a in AGES.values()]
    model = SpreadModel(len(ends)).fit(learn)
    print("r", model.r)
    for trust in (1.0, 0.5, 0.25, 0.12):
        model.trust = trust
        model.tune(tune[:half], times)
        print("trust", trust)
        print(compare(learn, tune[half:], ends, model).round(1).to_string(index=False))


def breakout(score, final, share=0.01):
    """Of the top 1% picked by `score`, how many really ended in the top 1%?"""
    n = int(len(final) * share)
    picked = np.argsort(-score, kind="stable")[:n]
    return 100 * np.mean(final[picked] >= np.sort(final)[-n])


def trained():
    learn, ends, _ = load(LEARN)
    tune, _, _ = load(TUNE)
    model = SpreadModel(len(ends)).fit(learn)
    model.trust = TRUST
    return model, learn, tune, ends


def test():
    """Main question, fixed in advance: seen for 30 minutes, does the model's
    typical (median) miss beat the regression's? The other rows are extra."""
    model, learn, tune, ends = trained()
    times = [int(np.flatnonzero(ends == a)[0]) for a in AGES.values()]
    model.tune(tune, times)
    other, _, day = load(TEST)
    past = np.concatenate([learn, tune])
    print(f"{len(past):,} posts to learn from, {len(other):,} later posts to test on")
    result = compare(past, other, ends, model)
    print(result.round(1).to_string(index=False))
    result.to_csv(OUT / "real_spread.csv", index=False, float_format="%.1f")

    final, t = other.sum(1), times[2]
    mine, rival = model.forecast(other, t)[:, 1], regression(past, other, t)
    print("\nSeen for 30 minutes, typical miss on each test day (model, regression):")
    whole = day.astype(int)
    for d in np.unique(whole):
        k = whole == d
        print(f"  day {d}: {k.sum():6,} posts  {np.median(miss(mine[k], final[k])):5.1f}%"
              f"  {np.median(miss(rival[k], final[k])):5.1f}%")
    print("\nPicking the 1% of posts that end up biggest, share picked correctly:")
    for name, t in zip(AGES, times):
        now = other[:, :t + 1].sum(1)
        print(f"  {name:8s} model {breakout(model.forecast(other, t)[:, 1], final):.0f}%"
              f"   regression {breakout(regression(past, other, t), final):.0f}%"
              f"   biggest so far {breakout(now, final):.0f}%")


def examples():
    """Replay data for the website: 9 test posts drawn at random, 3 per size."""
    model, _, tune, ends = trained()
    at = sorted({int(np.argmin(np.abs(np.log(ends / m / 60)))) for m in
                 (5, 10, 15, 20, 30, 45, 60, 90, 120, 180, 270, 360, 540, 720, 1080,
                  1440, 2160, 2880, 4320)})
    model.tune(tune[:2500], at)
    other, _, day = load(TEST)
    final, rng, out = other.sum(1), np.random.default_rng(2027), []
    for low, high in ((50, 200), (200, 1000), (1000, 1e9)):
        for k in rng.choice(np.flatnonzero((final >= low) & (final < high)), 3, False):
            out.append(dict(
                date=str((pd.Timestamp("2011-10-07") + pd.Timedelta(days=day[k])).date()),
                path=np.cumsum(other[k]).astype(int).tolist(),
                guess=[np.round(model.forecast(other[k:k + 1], t)[0]).astype(int).tolist()
                       for t in at]))
    (OUT / "real_spread_examples.json").write_text(json.dumps(
        dict(ends=ends.astype(int).tolist(), at=at, posts=out), separators=(",", ":")))


if __name__ == "__main__":
    jobs = dict(data=data, dev=dev, test=test, examples=examples)
    if len(sys.argv) != 2 or sys.argv[1] not in jobs:
        sys.exit(__doc__)
    jobs[sys.argv[1]]()
