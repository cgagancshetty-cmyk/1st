"""News events: the data format, a simulator, and a CSV loader."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .network import scale_free, spread_sir


@dataclass
class Event:
    """One news story. Index 0 of `mentions`/`returns` is the news step."""
    name: str
    mentions: np.ndarray        # posts or articles per step
    returns: np.ndarray         # price change per step, in percent
    base: float                 # normal mentions per step before the news
    sigma: float                # normal price noise per step, in percent
    group: str = ""             # events sharing a group (e.g. a day) are related


def make_events(n_events, rng, world="slow", steps=120, pre=60, people=2000):
    """Simulate events with a network, NOT with the formula being fitted.

    world="slow":    the price follows the news as it spreads.
    world="instant": the whole price move happens at step 0, so there is
                     nothing left to predict. Used as an honesty check.
    """
    if world not in ("slow", "instant"):
        raise ValueError(f"unknown world {world!r}")
    graphs = [scale_free(people, 4, rng) for _ in range(5)]
    events = []
    for j in range(n_events):
        graph = graphs[rng.integers(len(graphs))]
        seeds = rng.choice(people, rng.integers(5, 30), replace=False)
        new = spread_sir(graph, seeds, p=rng.uniform(0.004, 0.02),
                         gamma=rng.uniform(0.0, 0.04), steps=steps, rng=rng)
        impact = rng.normal(0, 2.0)      # percent
        sigma = rng.uniform(0.05, 0.15)
        base = rng.uniform(1, 5)
        scale = rng.uniform(0.1, 0.5)    # posts per new hearer
        move = impact * new / people
        if world == "instant":
            move = np.zeros(steps)
            move[0] = impact
        before = rng.normal(0, sigma, pre)
        events.append(Event(
            name=f"{world}-{j:03d}",
            mentions=rng.poisson(base + scale * new).astype(float),
            returns=move + rng.normal(0, sigma, steps),
            base=max(rng.poisson(base, pre).mean(), 0.1),
            sigma=before.std(ddof=1)))
    return events


def load_csv(path, pre=60, steps=120):
    """Load real events. Columns: event, step, mentions, price.

    Steps must be evenly spaced, with step 0 the one where the news came out
    and steps -pre .. -1 before it. An optional `group` column (e.g. the date)
    marks events that may move together.
    """
    frame = pd.read_csv(path)
    missing = {"event", "step", "mentions", "price"} - set(frame.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    events = []
    for name, rows in frame.groupby("event", sort=False):
        if rows["step"].duplicated().any():
            raise ValueError(f"{name}: a step appears twice")
        group = str(rows["group"].iloc[0]) if "group" in rows else str(name)
        rows = rows.set_index("step").reindex(range(-pre, steps))
        if rows[["mentions", "price"]].isna().any().any():
            raise ValueError(f"{name}: needs every step from {-pre} to {steps - 1}")
        if (rows["price"] <= 0).any():
            raise ValueError(f"{name}: prices must be above zero")
        returns = 100 * np.log(rows["price"]).diff()
        sigma = returns.loc[:-1].std()
        if not sigma > 0:
            raise ValueError(f"{name}: price never moves before the news")
        events.append(Event(str(name), rows["mentions"].loc[0:].to_numpy(float),
                            returns.loc[0:].to_numpy(),
                            max(rows["mentions"].loc[:-1].mean(), 0.1), sigma, group))
    return events
