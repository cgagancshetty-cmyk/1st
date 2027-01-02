import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))

from infodiff import epidemic, network
from infodiff.backtest import backtest, summarise
from infodiff.events import Event, load_csv, make_events
from infodiff.model import DiffusionModel


@pytest.mark.parametrize("kind", ["SI", "SIR", "SIS", "SIRS"])
def test_epidemic_shares_add_to_one(kind):
    s, i, r, _ = epidemic.simulate(0.4, 0.1, 0.05, kind=kind)
    assert np.allclose(s + i + r, 1)
    assert min(s.min(), i.min(), r.min()) >= 0


def test_vectorised_curves_match_single_run():
    curve = epidemic.heard_curves([0.4], [0.1], [0.01], 120)[0]
    assert np.allclose(curve, epidemic.simulate(0.4, 0.1, i0=0.01)[3])


def test_cascade_extremes():
    g = network.scale_free(200, 3, np.random.default_rng(0))
    rng = np.random.default_rng(1)
    assert network.independent_cascade(g, [0], 0.0, rng).sum() == 1
    assert network.independent_cascade(g, [0], 1.0, rng).sum() == 200
    assert network.linear_threshold(g, np.arange(200), rng).sum() == 200


def test_influence_picks_the_hub_of_a_star():
    leaves = np.arange(1, 30)
    hub = np.zeros(29, int)
    star = 30, np.r_[hub, leaves], np.r_[leaves, hub]
    assert network.maximise_influence(star, 1, 0.5, np.random.default_rng(0)) == [0]


def test_forecast_never_uses_the_future():
    events = make_events(12, np.random.default_rng(0))
    model = DiffusionModel().fit(events[:10], rounds=2)
    e = events[11]
    before = model.predict(e, 20).remaining
    e.returns[21:] = 99
    e.mentions[21:] = 999
    assert model.predict(e, 20).remaining == before


def test_recovers_known_impact_and_spread():
    rng = np.random.default_rng(3)
    model = DiffusionModel()
    for impact in (-3.0, 2.0):
        heard = epidemic.simulate(0.2, 0.04, i0=0.005)[3]
        new = np.diff(heard, prepend=0)
        e = Event("known", rng.poisson(3 + 500 * new).astype(float),
                  impact * new + rng.normal(0, 0.02, 120), 3.0, 0.02)
        f = model.predict(e, 60)
        assert f.impact == pytest.approx(impact * heard[-1], rel=0.1)
        assert f.spread == pytest.approx(heard[60] / heard[-1], abs=0.05)


def test_profit_includes_cost():
    events = make_events(12, np.random.default_rng(0))
    model = DiffusionModel().fit(events[:10], rounds=2)
    t = backtest(model, events[10:], cost=0.1)
    assert np.allclose(t.profit, t.side * t.actual - 0.1 * t.side.abs())


def test_csv_round_trip_and_gap(tmp_path):
    step = np.arange(-60, 120)
    price = 100 * np.exp(np.random.default_rng(0).normal(0, .001, 180).cumsum())
    f = pd.DataFrame(dict(event="a", step=step, mentions=3, price=price))
    f.to_csv(tmp_path / "ok.csv", index=False)
    e = load_csv(tmp_path / "ok.csv")[0]
    assert len(e.returns) == 120 and e.base == 3
    assert np.isclose(e.returns[0], 100 * np.log(price[60] / price[59]))
    f.drop(index=100).to_csv(tmp_path / "gap.csv", index=False)
    with pytest.raises(ValueError, match="needs every step"):
        load_csv(tmp_path / "gap.csv")


def test_events_on_one_day_count_as_one_piece_of_evidence():
    events = make_events(30, np.random.default_rng(0))
    model = DiffusionModel().fit(events[:10], rounds=2)
    test = events[10:]
    trades = backtest(model, test, times=(20,))
    for e in test:
        e.group = "same day"
    row = summarise(trades, events[:10], test).iloc[0]
    assert np.isclose(row.low, row.high)


def test_blocks_are_ignored_until_published():
    rng = np.random.default_rng(0)
    ends = np.array([10, 25, 40])
    def event(counts):
        return Event("b", np.array(counts, float), rets, 1.0, 0.1, ends=ends)
    rets = rng.normal(0, 0.1, 120)
    model = DiffusionModel(scales=(1, 300))
    low, high = event([3, 2, 2]), event([3, 90, 90])
    # Block 2 covers steps 0-24, so it is first known at the end of step 24.
    assert model.predict(low, 23).spread == model.predict(high, 23).spread
    assert model.predict(low, 24).spread != model.predict(high, 24).spread


def test_one_step_blocks_match_per_step_counts():
    e = make_events(1, np.random.default_rng(0))[0]
    model = DiffusionModel()
    plain = model.predict(e, 30)
    e.ends = np.arange(1, 121)
    assert np.isclose(model.predict(e, 30).remaining, plain.remaining)


def test_story_needs_three_sites_and_must_be_new():
    import headline_events as h
    t0 = pd.Timestamp("2026-12-07 16:00", tz="UTC")
    def table(items):
        f = pd.DataFrame(items, columns=["minute", "site", "title"])
        f["published"] = t0 + pd.to_timedelta(f["minute"], unit="min")
        f["words"] = [h.main_words(x, "BA") for x in f["title"]]
        return f
    a = "Boeing wins huge Pentagon tanker contract"
    b = "Pentagon hands Boeing huge tanker contract win"
    files = pd.DatetimeIndex([t0, t0 + pd.Timedelta("15min")])
    good = table([(0, "x", a), (0, "y", b), (15, "z", a)])
    assert h.first_story(good, files)[0] == files[1]
    assert h.first_story(table([(0, "x", a)] * 5), files) is None
    old = table([(-120, "w", a), (0, "x", a), (0, "y", b), (15, "z", a)])
    assert h.first_story(old, files) is None


def test_small_company_headlines_skip_namesakes(monkeypatch):
    import headline_events as h
    monkeypatch.setattr(h, "PATTERNS", {
        "BRC": h.re.compile(h.re.escape("brady")),
        "JBLU": h.re.compile(h.re.escape("jetblue airways"))})
    assert not h.about_company("Tom Brady signs record deal", "BRC")
    assert h.about_company("Brady (BRC) lifts outlook", "BRC")
    assert h.about_company("JetBlue Airways cuts forecast", "JBLU")
    assert not h.about_company("My trip on JetBlue Airways", "JBLU")


def test_first_step_model_learns_how_much_the_jump_covered():
    rng = np.random.default_rng(5)
    def sample(covered, n=150):
        shape = np.r_[covered, np.full(20, (1 - covered) / 20), np.zeros(20)]
        return [Event(str(j), np.zeros(41), rng.normal(0, 10) * shape
                      + rng.normal(0, 0.5, 41), 1.0, 0.5) for j in range(n)]
    for covered, left in ((0.6, 0.4), (1.0, 0.0)):
        model = DiffusionModel(steps=41, use_mentions=False, first_step=True,
                               starts=(0.05, 0.2, 0.4, 0.6, 0.8, 0.9, 0.97, 0.995))
        model.fit(sample(covered))
        jump = Event("j", np.zeros(41), np.r_[10 * covered, np.zeros(40)], 1.0, 0.5)
        jump.returns[1] = 10 * (1 - covered) / 20
        assert model.predict(jump, 1).remaining == pytest.approx(10 * left, abs=2)


def test_one_pass_forecasts_match_separate_ones():
    events = make_events(8, np.random.default_rng(2))
    model = DiffusionModel().fit(events[:6], rounds=2)
    times = (40, 5, 20)
    together = model.predict_many(events[7], times)
    for t, f in zip(times, together):
        alone = model.predict(events[7], t)
        assert np.isclose(f.remaining, alone.remaining, rtol=1e-9)
        assert np.isclose(f.remaining_sd, alone.remaining_sd, rtol=1e-9)
        assert np.isclose(f.spread, alone.spread, rtol=1e-9)


def test_spread_forecast_never_uses_the_future():
    from real_spread import SpreadModel
    rng = np.random.default_rng(0)
    counts = rng.poisson(3, (40, 30)).astype(np.float32)
    model = SpreadModel(30, sizes=6).fit(counts, rounds=2)
    changed = counts.copy()
    changed[:, 11:] = 999
    assert np.allclose(model.forecast(counts, 10), model.forecast(changed, 10))
    assert np.all(model.forecast(counts, 10)[:, 0] >= counts[:, :11].sum(1))
