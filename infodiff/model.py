"""The main model: estimate how far news has spread and what move is left.

It tries thousands of possible spreading curves, scores each against the
mentions and prices seen so far, and averages them by how well they fit.
What counts as a "usual" curve is learned from past (training) events.

    returns[t]  ~ Normal(impact * new_share[t], sigma)
    mentions[t] ~ NegativeBinomial(mean = base + scale * new_share[t], r)
    impact      ~ Normal(0, tau)        tau is learned
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from scipy.special import gammaln, logsumexp

from .epidemic import heard_curves


@dataclass
class Forecast:
    remaining: float     # expected further price move, percent
    remaining_sd: float
    impact: float        # expected total news-driven move, percent
    spread: float        # share of the eventual audience reached so far
    weights: np.ndarray  # probability of each spreading curve


class DiffusionModel:
    def __init__(self, steps=120, use_mentions=True, scales=(50, 2000),
                 start_max=0.05, starts=None, first_step=False):
        """scales: smallest and largest likely number of extra mentions in total.
        start_max: largest share that may already know when the event starts.
        starts: exact list of those shares to try, instead of start_max.
        first_step: also learn from the price jump at step 0. Needed when the
        question is how much of the move the first jump already covered."""
        self.steps = steps
        self.use_mentions = use_mentions
        beta = np.geomspace(0.03, 1.0, 18)
        ratio = np.array([0.0, 0.2, 0.45, 0.7])        # gamma / beta
        i0 = np.geomspace(0.0005, start_max, 7) if starts is None else np.array(starts)
        self.first = 0 if first_step else 1
        scale = np.geomspace(*scales, 9) if use_mentions else np.array([1.0])
        b, q, i = (g.ravel() for g in np.meshgrid(beta, ratio, i0, indexing="ij"))
        # Each curve is stored once. The mention scales only matter for mentions,
        # so prices are scored per curve, not per curve and scale.
        self.beta, self.gamma, self.i0, self.scale = b, b * q, i, scale
        self.heard = heard_curves(b, b * q, i, steps)
        self.new = np.diff(self.heard, axis=1, prepend=0.0)
        n = b.size * scale.size
        self.log_prior = np.full(n, -np.log(n))       # curve by curve, then scale
        self.tau2 = 4.0
        self.r = 10.0

    def _mention_steps(self, event, t, rs=None):
        """Score of each mention count up to step t, and when it was known.

        Returns one array (curves, scales, counts) per value of r in `rs`, and for
        every step 0..t how many counts were available by then.
        """
        if event.ends is None:
            new, known = self.new[:, :t + 1], np.arange(1, t + 2)
        else:                            # only blocks already published
            ends = event.ends[event.ends <= t + 1]
            new = np.diff(self.heard[:, ends - 1], axis=1, prepend=0.0)
            known = np.searchsorted(ends, np.arange(1, t + 2), side="right")
        m = event.mentions[:new.shape[1]]
        mu = event.base + self.scale[:, None] * new[:, None, :]
        log_mu = m * np.log(mu)          # shared by every r
        return [log_mu - (m + r) * np.log(r + mu) + r * np.log(r)
                + gammaln(m + r) - gammaln(r) - gammaln(m + 1)
                for r in (rs or [self.r])], known

    def _combine(self, xx, xy, sigma, mention_score):
        """Turn running totals into curve weights and impact mean/variance."""
        s2 = sigma ** 2
        var = 1.0 / (1.0 / self.tau2 + xx / s2)
        mean = var * xy / s2
        price_score = 0.5 * np.log(var / self.tau2) + 0.5 * mean ** 2 / var
        score = (self.log_prior.reshape(self.beta.size, -1)
                 + price_score[:, None] + mention_score)
        total = logsumexp(score)
        return np.exp(score - total), mean, var, total

    def _posteriors(self, event, times):
        """Posterior at several steps from ONE pass over the data.

        Everything the model needs is a running total, so a later step only adds
        to what an earlier one already worked out.
        """
        t = max(times)
        x = self.new[:, self.first:t + 1]
        xx = np.cumsum(x * x, axis=1)
        xy = np.cumsum(x * event.returns[self.first:t + 1], axis=1)
        if self.use_mentions:
            (steps,), known = self._mention_steps(event, t)
            running = np.cumsum(steps, axis=2)
        for k in times:
            score = (running[:, :, known[k] - 1]
                     if self.use_mentions and known[k] else 0.0)
            w, mean, var, _ = self._combine(
                xx[:, k - self.first], xy[:, k - self.first], event.sigma, score)
            yield k, w.sum(1), mean, var

    def fit(self, events, rounds=8):
        """Learn usual curves, usual impact size and mention noise (EM)."""
        if not events:
            raise ValueError("need at least one training event")
        last = self.steps - 1
        flat = np.full(self.log_prior.size, 1.0 / self.log_prior.size)
        # Totals for every event, worked out once. The learning rounds below only
        # combine them and never go back to the raw data.
        x = self.new[:, self.first:]
        xx = (x * x).sum(1)
        xys = np.array([e.returns[self.first:self.steps] for e in events]) @ x.T
        scores = [0.0] * len(events)
        if self.use_mentions:
            rs = [2.0, 5.0, 10.0, 30.0, 100.0]
            with ThreadPoolExecutor() as pool:       # events don't affect each other
                table = list(pool.map(lambda e: [
                    s.sum(2) for s in self._mention_steps(e, last, rs)[0]], events))
            fits = [sum(self._combine(xx, xy, e.sigma, row[j])[3]
                        for e, xy, row in zip(events, xys, table))
                    for j in range(len(rs))]
            best = int(np.argmax(fits))
            self.r, scores = rs[best], [row[best] for row in table]
        for _ in range(rounds):
            weights, second = np.zeros_like(flat), 0.0
            for e, xy, score in zip(events, xys, scores):
                w, mean, var, _ = self._combine(xx, xy, e.sigma, score)
                weights += w.ravel()
                second += w.sum(1) @ (mean ** 2 + var)
            # Keep 10% on every curve so unusual stories stay possible.
            self.log_prior = np.log(0.9 * weights / len(events) + 0.1 * flat)
            self.tau2 = max(second / len(events), 1e-6)
        return self

    def predict(self, event, t):
        """Forecast from step t to the end, using data up to step t only."""
        return self.predict_many(event, [t])[0]

    def predict_many(self, event, times):
        """Forecasts at several steps, for little more than the cost of the last."""
        if not all(1 <= t < self.steps - 1 for t in times):
            raise ValueError(f"t must be from 1 to {self.steps - 2}")
        out = {t: self._forecast(t, w, mean, var)
               for t, w, mean, var in self._posteriors(event, sorted(set(times)))}
        return [out[t] for t in times]

    def _forecast(self, t, w, mean, var):
        left = self.heard[:, -1] - self.heard[:, t]
        remaining = w @ (mean * left)
        second = w @ ((mean ** 2 + var) * left ** 2)
        return Forecast(remaining=float(remaining),
                        remaining_sd=float(np.sqrt(max(second - remaining ** 2, 0))),
                        impact=float(w @ (mean * self.heard[:, -1])),
                        spread=float(w @ (self.heard[:, t] / self.heard[:, -1])),
                        weights=w)
