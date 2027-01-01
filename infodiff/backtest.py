"""Test the model on events it was not trained on, including trading costs."""
import numpy as np
import pandas as pd


def backtest(model, events, times=(5, 10, 20, 30, 45, 60), cost=0.10):
    """One row per event and decision time. `cost` is round trip, percent."""
    rows = []
    for e in events:
        for t, f in zip(times, model.predict_many(e, times)):
            actual = e.returns[t + 1:].sum()
            side = np.sign(f.remaining) * (abs(f.remaining) > cost)
            rows.append(dict(event=e.name, t=t, predicted=f.remaining,
                             actual=actual, spread=f.spread, side=side,
                             profit=side * actual - cost * abs(side)))
    return pd.DataFrame(rows)


def fit_momentum(events, t, first=1):
    """Simple rival: the remaining move is a fixed multiple of the move so far."""
    x = np.array([e.returns[first:t + 1].sum() for e in events])
    y = np.array([e.returns[t + 1:].sum() for e in events])
    return (x @ y) / (x @ x)


def summarise(trades, train, test, cost=0.10, seed=0, first=1):
    """Table per decision time.

    skill = 1 - squared error / squared error of guessing "no change".
    Above 0 beats that guess. Profit is the average per event, after costs,
    counting events with no trade as 0, with a 95% bootstrap range.
    edge_low/edge_high: 95% range for our profit minus momentum's profit.
    """
    rng = np.random.default_rng(seed)
    out = []
    for t, g in trades.groupby("t"):
        y = g["actual"].to_numpy()
        k = fit_momentum(train, t, first)
        m = k * np.array([e.returns[first:t + 1].sum() for e in test])
        m_side = np.sign(m) * (abs(m) > cost)
        profit = g["profit"].to_numpy()
        rival = m_side * y - cost * abs(m_side)
        # Resample whole groups, so related events are not counted as separate
        # evidence. Events without a group each form their own.
        _, group = np.unique([e.group or e.name for e in test], return_inverse=True)
        size = np.bincount(group)
        pick = rng.integers(size.size, size=(5000, size.size))
        boots, edge = (np.bincount(group, v)[pick].sum(1) / size[pick].sum(1)
                       for v in (profit, profit - rival))
        out.append(dict(
            t=t, spread=g["spread"].mean(),
            skill=1 - ((y - g["predicted"]) ** 2).sum() / (y ** 2).sum(),
            momentum_skill=1 - ((y - m) ** 2).sum() / (y ** 2).sum(),
            trades=int((g["side"] != 0).sum()), profit=profit.mean(),
            low=np.quantile(boots, 0.025), high=np.quantile(boots, 0.975),
            momentum_profit=rival.mean(),
            edge_low=np.quantile(edge, 0.025),
            edge_high=np.quantile(edge, 0.975)))
    return pd.DataFrame(out)
