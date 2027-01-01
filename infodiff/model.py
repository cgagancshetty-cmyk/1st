"""The main model: estimate how far news has spread and what move is left.

It tries thousands of possible spreading curves, scores each against the
mentions and prices seen so far, and averages them by how well they fit.
What counts as a "usual" curve is learned from past (training) events.

    returns[t]  ~ Normal(impact * new_share[t], sigma)
    mentions[t] ~ NegativeBinomial(mean = base + scale * new_share[t], r)
    impact      ~ Normal(0, tau)        tau is learned
"""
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
    weights: np.ndarray  # probability of each candidate curve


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
        b, q, i, c = (g.ravel() for g in
                      np.meshgrid(beta, ratio, i0, scale, indexing="ij"))
        self.beta, self.gamma, self.i0, self.scale = b, b * q, i, c
        self.heard = heard_curves(b, b * q, i, steps)
        self.new = np.diff(self.heard, axis=1, prepend=0.0)
        self.log_prior = np.full(b.size, -np.log(b.size))
        self.tau2 = 4.0
        self.r = 10.0

    def _mention_score(self, event, t):
        """Log-likelihood of the mentions in steps 0..t under every curve."""
        if not self.use_mentions:
            return 0.0
        r = self.r
        if event.ends is None:
            m, new = event.mentions[:t + 1], self.new[:, :t + 1]
        else:                            # only blocks already published
            ready = event.ends <= t + 1
            if not ready.any():
                return 0.0
            m = event.mentions[ready]
            new = np.diff(self.heard[:, event.ends[ready] - 1], axis=1, prepend=0.0)
        mu = event.base + self.scale[:, None] * new
        return (r * np.log(r / (r + mu)) + m * np.log(mu / (r + mu))).sum(1) + (
            gammaln(m + r) - gammaln(r) - gammaln(m + 1)).sum()

    def _posterior(self, event, t, mention_score=None):
        """Use steps 0..t only. Returns weights and impact mean/variance."""
        if mention_score is None:
            mention_score = self._mention_score(event, t)
        # Step 0's price jump is left out unless first_step was chosen.
        x, y = self.new[:, self.first:t + 1], event.returns[self.first:t + 1]
        s2 = event.sigma ** 2
        var = 1.0 / (1.0 / self.tau2 + (x * x).sum(1) / s2)
        mean = var * (x @ y) / s2
        log_like = 0.5 * np.log(var / self.tau2) + 0.5 * mean ** 2 / var
        score = self.log_prior + log_like + mention_score
        total = logsumexp(score)
        return np.exp(score - total), mean, var, total

    def fit(self, events, rounds=8):
        """Learn usual curves, usual impact size and mention noise (EM)."""
        if not events:
            raise ValueError("need at least one training event")
        last = self.steps - 1
        flat = np.full(self.beta.size, 1.0 / self.beta.size)
        if self.use_mentions:
            fits = {}
            for r in (2.0, 5.0, 10.0, 30.0, 100.0):
                self.r = r
                fits[r] = sum(self._posterior(e, last)[3] for e in events)
            self.r = max(fits, key=fits.get)
        # Mention scores don't change between rounds, so work them out once.
        scores = [self._mention_score(e, last) for e in events]
        for _ in range(rounds):
            weights, second = np.zeros_like(flat), 0.0
            for e, known in zip(events, scores):
                w, mean, var, _ = self._posterior(e, last, known)
                weights += w
                second += w @ (mean ** 2 + var)
            # Keep 10% on every curve so unusual stories stay possible.
            self.log_prior = np.log(0.9 * weights / len(events) + 0.1 * flat)
            self.tau2 = max(second / len(events), 1e-6)
        return self

    def predict(self, event, t):
        """Forecast from step t to the end, using data up to step t only."""
        if not 1 <= t < self.steps - 1:
            raise ValueError(f"t must be from 1 to {self.steps - 2}")
        w, mean, var, _ = self._posterior(event, t)
        left = self.heard[:, -1] - self.heard[:, t]
        remaining = w @ (mean * left)
        second = w @ ((mean ** 2 + var) * left ** 2)
        return Forecast(remaining=float(remaining),
                        remaining_sd=float(np.sqrt(max(second - remaining ** 2, 0))),
                        impact=float(w @ (mean * self.heard[:, -1])),
                        spread=float(w @ (self.heard[:, t] / self.heard[:, -1])),
                        weights=w)
