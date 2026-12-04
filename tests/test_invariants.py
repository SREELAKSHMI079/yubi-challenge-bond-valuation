import copy
import math
from datetime import timedelta

import numpy as np
import pytest

from illiquid.cli import next_business_day
from illiquid.conformal import AdaptiveConformal, conformal_quantile
from illiquid.data import Bond, Market, Trade, load_csv, save_csv, simulate
from illiquid.engine import ValuationEngine, group_by_day, observed_spread
from illiquid.evaluate import split, walk_forward
from illiquid.features import NEVER


def test_conformal_quantile_order_statistic():
    assert conformal_quantile(range(1, 20), 0.1) == 18
    assert conformal_quantile([1.0, 2.0], 0.1) == math.inf


def test_split_conformal_coverage_on_exchangeable_data():
    rng = np.random.default_rng(0)
    hits = [abs(rng.standard_t(3)) <= conformal_quantile(np.abs(rng.standard_t(3, 200)), 0.1)
            for _ in range(4000)]
    assert 0.885 <= np.mean(hits) <= 0.92


def test_adaptive_widens_after_misses():
    cal = AdaptiveConformal(list(np.linspace(0, 1, 500)), 0.1)
    before = cal.quantile()
    for _ in range(5):
        cal.update([5.0] * 20, cal.quantile())
    assert cal.quantile() > before


def test_intervals_ordered_nested_and_point_inside(market, engine):
    day = next_business_day(engine.last_day)
    live = [b for b in market.bonds.values() if b.terms.maturity > day]
    for b in live:
        a, c = engine.value(b, day, 0.80), engine.value(b, day, 0.90)
        assert c.low <= a.low <= a.price <= a.high <= c.high
        assert all(map(math.isfinite, (c.low, c.price, c.high)))


def test_unseen_issuer_is_priced_and_flagged(market, engine):
    day = next_business_day(engine.last_day)
    base = next(b for b in market.bonds.values() if b.terms.maturity > day)
    new = Bond("NEW1", "NEWCO", base.sector, base.rating, 1, base.size_cr, base.terms)
    v = engine.value(new, day)
    assert v.confidence == "LOW" and v.evidence == "never traded" and len(v.warnings) >= 2


def test_out_of_range_terms_flagged(market, engine):
    day = next_business_day(engine.last_day)
    b = next(b for b in market.bonds.values() if b.terms.maturity > day)
    huge = Bond("BIG", b.issuer, b.sector, b.rating, b.secured, 1e9, b.terms)
    v = engine.value(huge, day)
    assert v.confidence == "LOW" and any("outside" in w for w in v.warnings)


def test_no_look_ahead(market):
    """Corrupting the future must not change any quote made before it."""
    train, test = split(market)
    day = test[0][0]
    bonds = [market.bonds[t.bond_id] for t in test[0][1]]
    clean = ValuationEngine().fit(train).predict_spreads(bonds, day)[0]
    poisoned = [Trade(t.day, t.bond_id, t.price * 0.7) if t.day >= day else t for t in market.trades]
    visible = [t for t in poisoned if t.day < day]
    again = ValuationEngine().fit(Market(market.bonds, visible, market.curves, {}))
    np.testing.assert_array_equal(clean, again.predict_spreads(bonds, day)[0])


def test_past_dates_and_double_observation_rejected(engine):
    e = copy.deepcopy(engine)
    some = list(e.market.bonds.values())[:1]
    with pytest.raises(ValueError):
        e.predict_spreads(some, e.last_day - timedelta(days=1))
    with pytest.raises(ValueError):
        e.observe_day(e.last_day, [])


def test_fat_finger_print_is_bounded(market):
    train, test = split(market)
    engine = ValuationEngine().fit(train)
    day, trades = test[0]
    victim = market.bonds[trades[0].bond_id]
    nxt = test[1][0]
    clean, dirty = copy.deepcopy(engine), copy.deepcopy(engine)
    clean.market = dirty.market = market
    clean.observe_day(day, [trades[0]])
    dirty.observe_day(day, [Trade(day, victim.bond_id, trades[0].price * 0.5)])
    s0, sig, _ = clean.predict_spreads([victim], nxt)
    s1 = dirty.predict_spreads([victim], nxt)[0]
    raw_jump = abs(observed_spread(market, Trade(day, victim.bond_id, trades[0].price * 0.5))
                   - observed_spread(market, trades[0]))
    assert abs(s1[0] - s0[0]) < 0.25 * raw_jump


def test_determinism(market, engine):
    other = ValuationEngine().fit(market)
    day = next_business_day(engine.last_day)
    bonds = [b for b in market.bonds.values() if b.terms.maturity > day]
    np.testing.assert_array_equal(engine.predict_spreads(bonds, day)[0],
                                  other.predict_spreads(bonds, day)[0])
    assert simulate(seed=5, n_days=40).trades == simulate(seed=5, n_days=40).trades


def test_out_of_sample_seed_beats_baselines_and_covers():
    """A market the design was not tuned on, with a spread shock in the test window."""
    r = walk_forward(simulate(seed=41, n_issuers=60, n_days=300, trades_per_day=50))
    assert r["mae_bps"]["model"] < r["mae_bps"]["last_trade"] < r["mae_bps"]["matrix_prior"]
    assert 0.87 <= r["coverage"]["0.9"] <= 0.93
    assert 0.76 <= r["coverage"]["0.8"] <= 0.84


def test_ages_are_never_for_unknown(engine, market):
    b = next(iter(market.bonds.values()))
    new = Bond("Z", "Z", b.sector, b.rating, 0, 10, b.terms)
    assert engine.state.ages(new, engine.last_day) == (NEVER, NEVER)


def test_csv_round_trip_and_bad_row_reports_location(tmp_path):
    m = simulate(seed=1, n_issuers=5, n_days=10, trades_per_day=5)
    save_csv(m, tmp_path)
    loaded = load_csv(tmp_path)
    assert len(loaded.trades) == len(m.trades) and set(loaded.bonds) == set(m.bonds)
    with open(tmp_path / "trades.csv", "a") as f:
        f.write("2024-01-02,NOPE,99\n")
    with pytest.raises(ValueError, match=r"trades\.csv:52"):
        load_csv(tmp_path)


def test_too_little_data_refused():
    with pytest.raises(ValueError):
        ValuationEngine().fit(simulate(seed=1, n_issuers=5, n_days=10, trades_per_day=5))


def test_days_group_sorted(market):
    days = [d for d, _ in group_by_day(market.trades)]
    assert days == sorted(set(days))


def test_never_traded_bond_never_graded_above_low(market, engine):
    """Regression: a tight interval once earned a never-traded bond a HIGH grade."""
    day = next_business_day(engine.last_day)
    b = next(b for b in market.bonds.values() if b.terms.maturity > day)
    twin = Bond("TWIN", b.issuer, b.sector, b.rating, b.secured, b.size_cr, b.terms)
    assert engine.value(twin, day).confidence == "LOW"
