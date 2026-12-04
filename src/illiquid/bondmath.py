"""Deterministic fixed-income math: day counts, schedules, price <-> yield.

Conventions: bullet bonds, face 100, schedule rolled backwards from maturity,
street-convention discounting at the coupon frequency, no holiday calendar.
"""
from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import date

DAY_COUNTS = ("30/360", "ACT/365F", "ACT/360", "ACT/ACT")
FREQUENCIES = (1, 2, 4, 12)
FACE = 100.0
Y_MIN, Y_MAX = -0.50, 5.0


def _is_month_end(d: date) -> bool:
    return d.day == calendar.monthrange(d.year, d.month)[1]


def add_months(d: date, months: int, eom: bool = False) -> date:
    y, m = divmod(d.year * 12 + d.month - 1 + months, 12)
    last = calendar.monthrange(y, m + 1)[1]
    return date(y, m + 1, last if eom else min(d.day, last))


def year_fraction(start: date, end: date, convention: str) -> float:
    if end < start:
        raise ValueError("end precedes start")
    if convention == "ACT/365F":
        return (end - start).days / 365.0
    if convention == "ACT/360":
        return (end - start).days / 360.0
    if convention == "30/360":  # bond basis
        d1 = min(start.day, 30)
        d2 = 30 if end.day == 31 and d1 == 30 else end.day
        return (360 * (end.year - start.year) + 30 * (end.month - start.month) + d2 - d1) / 360.0
    if convention == "ACT/ACT":  # ISDA: split by calendar year
        total, cur = 0.0, start
        while cur < end:
            stop = min(end, date(cur.year + 1, 1, 1))
            total += (stop - cur).days / (366.0 if calendar.isleap(cur.year) else 365.0)
            cur = stop
        return total
    raise ValueError(f"unknown day count {convention!r}")


@dataclass(frozen=True)
class Terms:
    coupon: float  # annual rate, decimal
    maturity: date
    frequency: int
    day_count: str

    def __post_init__(self):
        if self.frequency not in FREQUENCIES:
            raise ValueError(f"frequency must be one of {FREQUENCIES}")
        if self.day_count not in DAY_COUNTS:
            raise ValueError(f"day_count must be one of {DAY_COUNTS}")
        if not 0.0 <= self.coupon < 1.0:
            raise ValueError("coupon must be a decimal in [0, 1)")


def cashflows(t: Terms, settle: date) -> tuple[list[float], float, float]:
    """Return (remaining flows, fraction of a period to the next one, accrued interest)."""
    if settle >= t.maturity:
        raise ValueError("settlement on or after maturity")
    step, eom = 12 // t.frequency, _is_month_end(t.maturity)
    dates = [t.maturity]
    k = 1
    while dates[-1] > settle:
        dates.append(add_months(t.maturity, -step * k, eom))
        k += 1
    dates.reverse()  # dates[0] <= settle < dates[1]
    prev, nxt = dates[0], dates[1]

    def coupon_amount(a: date, b: date) -> float:
        # ACT/360 and ACT/365F pay actual days; the others pay equal instalments.
        if t.day_count in ("ACT/360", "ACT/365F"):
            return FACE * t.coupon * year_fraction(a, b, t.day_count)
        return FACE * t.coupon / t.frequency

    flows = [coupon_amount(a, b) for a, b in zip(dates, dates[1:])]
    flows[-1] += FACE
    if t.day_count == "30/360":
        elapsed = min(1.0, year_fraction(prev, settle, "30/360") * t.frequency)
    else:
        elapsed = (settle - prev).days / (nxt - prev).days
    accrued = coupon_amount(prev, nxt) * elapsed
    return flows, 1.0 - elapsed, accrued


def _dirty_and_slope(flows, stub, freq, y):
    base = 1.0 + y / freq
    if base <= 0:
        raise ValueError("yield too negative")
    pv = slope = 0.0
    df = base ** (-stub)
    for i, cf in enumerate(flows):
        term = cf * df
        pv += term
        slope -= term * (stub + i) / freq / base
        df /= base
    return pv, slope


def clean_price(t: Terms, settle: date, ytm: float) -> float:
    flows, stub, accrued = cashflows(t, settle)
    return _dirty_and_slope(flows, stub, t.frequency, ytm)[0] - accrued


def modified_duration(t: Terms, settle: date, ytm: float) -> float:
    flows, stub, _ = cashflows(t, settle)
    pv, slope = _dirty_and_slope(flows, stub, t.frequency, ytm)
    return -slope / pv


def yield_from_price(t: Terms, settle: date, price: float) -> float:
    """Safeguarded Newton: stays inside a shrinking bracket, so it always converges."""
    flows, stub, accrued = cashflows(t, settle)
    target = price + accrued
    lo, hi = Y_MIN, Y_MAX
    if not (_dirty_and_slope(flows, stub, t.frequency, hi)[0] <= target
            <= _dirty_and_slope(flows, stub, t.frequency, lo)[0]):
        raise ValueError(f"price {price} outside solvable yield range")
    y = min(max(t.coupon, 0.01), 1.0)
    for _ in range(200):
        pv, slope = _dirty_and_slope(flows, stub, t.frequency, y)
        diff = pv - target
        if abs(diff) < 1e-10:
            return y
        if diff > 0:
            lo = y
        else:
            hi = y
        step = y - diff / slope if slope else lo
        y = step if lo < step < hi else 0.5 * (lo + hi)
        if hi - lo < 1e-14:
            return y
    raise RuntimeError("yield solver did not converge")
