from datetime import date

import numpy as np
import pytest

from illiquid.bondmath import (DAY_COUNTS, FREQUENCIES, Terms, cashflows, clean_price,
                               modified_duration, year_fraction, yield_from_price)


def test_day_count_reference_values():
    a, b = date(2024, 1, 31), date(2024, 3, 31)
    assert year_fraction(a, b, "30/360") == pytest.approx(60 / 360)
    assert year_fraction(a, b, "ACT/360") == pytest.approx(60 / 360)
    assert year_fraction(a, b, "ACT/365F") == pytest.approx(60 / 365)
    assert year_fraction(date(2023, 7, 1), date(2024, 7, 1), "ACT/ACT") == pytest.approx(
        184 / 365 + 182 / 366)


def test_par_bond_prices_at_par_on_coupon_date():
    t = Terms(0.08, date(2030, 6, 15), 2, "30/360")
    assert clean_price(t, date(2025, 6, 15), 0.08) == pytest.approx(100.0, abs=1e-9)


def test_zero_coupon_closed_form():
    t = Terms(0.0, date(2030, 1, 1), 1, "30/360")
    assert clean_price(t, date(2025, 1, 1), 0.07) == pytest.approx(100 / 1.07 ** 5, abs=1e-9)


def test_end_of_month_schedule_and_single_period_left():
    t = Terms(0.06, date(2028, 8, 31), 2, "30/360")
    flows, stub, accrued = cashflows(t, date(2028, 3, 1))
    assert flows == [pytest.approx(103.0)]
    assert 0 < stub <= 1 and accrued >= 0


def test_price_yield_round_trip_random_terms():
    rng = np.random.default_rng(0)
    for _ in range(500):
        settle = date(2025, 1, 1)
        t = Terms(float(rng.uniform(0, 0.15)),
                  date.fromordinal(settle.toordinal() + int(rng.integers(1, 11000))),
                  int(rng.choice(FREQUENCIES)), str(rng.choice(DAY_COUNTS)))
        y = float(rng.uniform(-0.01, 0.30))
        assert yield_from_price(t, settle, clean_price(t, settle, y)) == pytest.approx(y, abs=1e-7)


def test_price_decreases_in_yield_and_duration_matches_finite_difference():
    t, s = Terms(0.09, date(2031, 3, 20), 4, "ACT/365F"), date(2025, 5, 2)
    prices = [clean_price(t, s, y) for y in np.linspace(0.01, 0.3, 50)]
    assert all(a > b for a, b in zip(prices, prices[1:]))
    h = 1e-6
    _, _, accrued = cashflows(t, s)
    fd = -(clean_price(t, s, 0.1 + h) - clean_price(t, s, 0.1 - h)) / (2 * h)
    assert modified_duration(t, s, 0.1) == pytest.approx(fd / (clean_price(t, s, 0.1) + accrued), rel=1e-6)


@pytest.mark.parametrize("bad", [dict(frequency=3), dict(day_count="X"), dict(coupon=8.0)])
def test_invalid_terms_rejected(bad):
    kw = dict(coupon=0.08, maturity=date(2030, 1, 1), frequency=2, day_count="30/360") | bad
    with pytest.raises(ValueError):
        Terms(**kw)


def test_matured_and_impossible_prices_rejected():
    t = Terms(0.08, date(2030, 1, 1), 2, "30/360")
    with pytest.raises(ValueError):
        clean_price(t, date(2030, 1, 1), 0.08)
    with pytest.raises(ValueError):
        yield_from_price(t, date(2025, 1, 1), 1e6)
