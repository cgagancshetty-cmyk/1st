"""Run everything: python run.py            (simulated events)
                   python run.py --csv FILE (your own events)
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from infodiff import epidemic, network
from infodiff.backtest import backtest, summarise
from infodiff.events import load_csv, make_events
from infodiff.model import DiffusionModel

OUT = Path(__file__).parent / "results"
BLUE, ORANGE, GREY = "#2563eb", "#ea580c", "#6b7280"


def style(ax, title, x, y):
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
    ax.set_xlabel(x), ax.set_ylabel(y)
    ax.spines[["top", "right"]].set_visible(False)


def plot_epidemics():
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.4), sharey=True)
    for ax, kind in zip(axes, ("SI", "SIR", "SIS", "SIRS")):
        s, i, r, _ = epidemic.simulate(0.25, 0.06, 0.03, kind=kind)
        ax.plot(100 * s, color=GREY, label="Not heard (S)")
        ax.plot(100 * i, color=ORANGE, label="Spreading it (I)")
        if kind in ("SIR", "SIRS"):
            ax.plot(100 * r, color=BLUE, label="Lost interest (R)")
        style(ax, kind, "Step", "People (%)" if kind == "SI" else "")
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout(), fig.savefig(OUT / "1_epidemic_models.png", dpi=160)
    plt.close(fig)


def network_study(rng):
    graph, k, p = network.scale_free(500, 3, rng), 5, 0.08
    picks = {"Greedy (CELF)": network.maximise_influence(graph, k, p, rng),
             "Most connected": np.argsort(-network.degrees(graph))[:k],
             "Random": None}
    print(f"\nInfluence: average people reached out of 500 from {k} starters")
    for name, seeds in picks.items():
        def start():
            return rng.choice(500, k, replace=False) if seeds is None else seeds
        ic = np.mean([network.independent_cascade(graph, start(), p, rng).sum()
                      for _ in range(1000)])
        lt = np.mean([network.linear_threshold(graph, start(), rng).sum()
                      for _ in range(1000)])
        print(f"  {name:15s} cascade {ic:6.1f}   threshold {lt:6.1f}")


def plot_event(model, events):
    """Show the test event with the biggest move (chosen after the fact)."""
    e = max(events, key=lambda e: abs(e.returns[1:].sum()))
    t = 20
    f = model.predict(e, t)
    price = np.cumsum(np.r_[0.0, e.returns[1:]])
    _, w, mean, _ = next(model._posteriors(e, [t]))
    path = (w * mean) @ (model.heard - model.heard[:, [t]])
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4))
    a.bar(range(len(e.mentions)), e.mentions, color=GREY, width=1.0)
    a.axvline(t, color=ORANGE)
    style(a, "Mentions per step", "Steps after the news", "Mentions")
    b.plot(price, color=GREY, label="Actual price")
    b.plot(range(t, model.steps), price[t] + path[t:], color=BLUE,
           label=f"Forecast made at step {t}")
    b.axvline(t, color=ORANGE)
    b.legend(frameon=False)
    style(b, f"Price: forecast {f.remaining:+.1f}% more, got "
             f"{e.returns[t + 1:].sum():+.1f}%", "Steps after the news", "Change (%)")
    fig.tight_layout(), fig.savefig(OUT / "2_example_event.png", dpi=160)
    plt.close(fig)


def plot_skill(tables, filename):
    fig, axes = plt.subplots(1, len(tables), figsize=(6 * len(tables), 4),
                             sharey=True, squeeze=False)
    for ax, (name, t) in zip(axes[0], tables.items()):
        ax.axhline(0, color="black", lw=0.8)
        ax.fill_between(t["t"], t["low"], t["high"], color=BLUE, alpha=0.15,
                        label="95% range")
        ax.plot(t["t"], t["profit"], "o-", color=BLUE, label="Diffusion model")
        ax.plot(t["t"], t["momentum_profit"], "o--", color=ORANGE, label="Momentum")
        style(ax, name, "Step when the trade is made", "Average profit per event (%)")
    axes[0][0].legend(frameon=False)
    fig.tight_layout(), fig.savefig(OUT / filename, dpi=160)
    plt.close(fig)


def study(events, cost, label, **settings):
    """First half trains, second half tests. CSV events must be oldest first."""
    half = len(events) // 2
    while half < len(events) and events[half].group and (
            events[half].group == events[half - 1].group):
        half += 1                        # never split one day across both halves
    if half == len(events):
        raise SystemExit("all events share one group: cannot train and test")
    train, test = events[:half], events[half:]
    tables = {}
    for variant, use in (("price + mentions", True), ("price only", False)):
        model = DiffusionModel(use_mentions=use, **settings).fit(train)
        trades = backtest(model, test, cost=cost)
        table = summarise(trades, train, test, cost=cost)
        print(f"\n{label} | {variant} | {len(train)} train, {len(test)} test, "
              f"cost {cost}%")
        print(table.round(3).to_string(index=False))
        slug = f"{label} {variant}".replace(" + ", " ").replace(" ", "_").lower()
        table.to_csv(OUT / f"{slug}.csv", index=False, float_format="%.4f")
        tables[variant] = (model, table)
    return tables["price + mentions"], test


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", help="event,step,mentions,price (oldest event first)")
    ap.add_argument("--mentions", help="block counts: event,end_step,mentions "
                    "(replaces the mentions in --csv)")
    ap.add_argument("--start-max", type=float, default=0.05, help="largest share "
                    "of people who may already know at step 0")
    ap.add_argument("--label", default="Your data", help="name for the saved files")
    ap.add_argument("--events", type=int, default=400)
    ap.add_argument("--cost", type=float, default=0.10, help="round trip, percent")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    if a.mentions and not a.csv:
        ap.error("--mentions needs --csv for the prices")
    OUT.mkdir(exist_ok=True)
    if a.csv:
        events = load_csv(a.csv, mentions_path=a.mentions)
        if len(events) < 20:
            ap.error("need at least 20 events to train and test")
        # Articles are far rarer than posts or trades, so expect smaller totals.
        settings = dict(start_max=a.start_max)
        if a.mentions:
            settings["scales"] = (1, 300)
        (_, table), _ = study(events, a.cost, a.label, **settings)
        slug = a.label.replace(" ", "_").lower()
        plot_skill({a.label: table}, f"4_{slug}_backtest.png")
        return
    rng = np.random.default_rng(a.seed)
    plot_epidemics()
    network_study(rng)
    (model, slow), test = study(make_events(a.events, rng, "slow"), a.cost, "Slow news")
    plot_event(model, test)
    (_, instant), _ = study(make_events(a.events, rng, "instant"), a.cost, "Instant news")
    plot_skill({"Slow news: price follows the spread": slow,
                "Instant news: nothing left to predict": instant}, "3_backtest.png")


if __name__ == "__main__":
    main()
