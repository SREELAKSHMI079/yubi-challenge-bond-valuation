"""Domain records, validated CSV I/O and a seeded synthetic market simulator."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from .bondmath import Terms, clean_price
from .curve import Curve

RATINGS = ("AAA", "AA", "A", "BBB", "BB", "B")
SECTORS = ("NBFC", "BANK", "INFRA", "POWER", "MFG", "REALTY")
CURVE_TENORS = (0.25, 0.5, 1, 2, 3, 5, 7, 10)


@dataclass(frozen=True)
class Bond:
    bond_id: str
    issuer: str
    sector: str
    rating: str
    secured: int
    size_cr: float
    terms: Terms

    def __post_init__(self):
        if self.rating not in RATINGS:
            raise ValueError(f"{self.bond_id}: rating must be one of {RATINGS}")
        if not self.size_cr > 0:
            raise ValueError(f"{self.bond_id}: size_cr must be positive")

    def tenor(self, on: date) -> float:
        return (self.terms.maturity - on).days / 365.0


@dataclass(frozen=True)
class Trade:
    day: date
    bond_id: str
    price: float  # clean


@dataclass
class Market:
    bonds: dict[str, Bond]
    trades: list[Trade]  # sorted by day
    curves: dict[date, Curve]
    truth: dict[tuple[date, str], float]  # simulator-only fair spread (decimal)


def simulate(seed: int = 7, n_issuers: int = 80, n_days: int = 500,
             trades_per_day: int = 60, shock_at: float = 0.88,
             shock_bps: float = 60.0) -> Market:
    """Latent spread = rating/sector/tenor structure + issuer, sector, market random walks.

    Liquidity is Pareto-like, 8% of bonds first trade late (cold start), trade noise is
    heavy-tailed and wider for illiquid names, and one market-wide spread shock hits
    at `shock_at` of the horizon.
    """
    rng = np.random.default_rng(seed)
    start = date(2024, 1, 1)
    days = []
    d = start
    while len(days) < n_days:
        if d.weekday() < 5:
            days.append(d)
        d += timedelta(days=1)

    rating_bps = np.array([60, 95, 150, 260, 430, 650.0])
    sector_bps = dict(zip(SECTORS, rng.normal(0, 35, len(SECTORS))))
    bonds, issuer_of, static = {}, [], []
    for i in range(n_issuers):
        sector = SECTORS[rng.integers(len(SECTORS))]
        r = int(rng.integers(len(RATINGS)))
        idio = rng.normal(0, 30)
        for j in range(int(rng.integers(2, 8))):
            bid = f"IN{i:03d}B{j}"
            freq = int(rng.choice([1, 2, 4, 12]))
            maturity = days[-1] + timedelta(days=int(rng.integers(120, 3200)))
            secured = int(rng.random() < 0.6)
            size = float(np.round(np.exp(rng.normal(5, 1)), 1))
            base_dc = ["30/360", "ACT/365F", "ACT/360", "ACT/ACT"][int(rng.integers(4))]
            coupon = float(np.round(0.067 + (rating_bps[r] + idio) / 1e4 + rng.normal(0, 0.006), 4))
            bonds[bid] = Bond(bid, f"ISS{i:03d}", sector, RATINGS[r], secured, size,
                              Terms(max(coupon, 0.0), maturity, freq, base_dc))
            issuer_of.append(i)
            static.append(rating_bps[r] + sector_bps[sector] + idio - 35 * secured
                          - 8 * np.log(size / 150))
    ids = list(bonds)
    n = len(ids)
    liquidity = rng.pareto(1.2, n) + 0.05
    late = rng.random(n) < 0.08  # never traded until the final 20% of days

    market_f, sector_f = 0.0, np.zeros(len(SECTORS))
    issuer_f = np.zeros(n_issuers)
    level, slope, curvature = 0.068, -0.006, 0.004
    trades, curves, truth = [], {}, {}
    for t, day in enumerate(days):
        market_f = 0.99 * market_f + rng.normal(0, 3.0)
        sector_f = 0.99 * sector_f + rng.normal(0, 2.0, len(SECTORS))
        issuer_f = 0.995 * issuer_f + rng.normal(0, 2.5, n_issuers)
        shock = shock_bps if t >= int(shock_at * n_days) else 0.0
        level += rng.normal(0, 0.0003) + 0.01 * (0.068 - level)
        slope += rng.normal(0, 0.0002) + 0.01 * (-0.006 - slope)
        true_curve = Curve([level, slope, curvature])
        curve = Curve.fit(CURVE_TENORS, [true_curve(x) + rng.normal(0, 0.0001) for x in CURVE_TENORS])
        curves[day] = curve

        weight = np.where(late & (t < int(0.8 * n_days)), 0.0, liquidity)
        for k in rng.choice(n, size=trades_per_day, p=weight / weight.sum()):
            bond = bonds[ids[k]]
            tenor = bond.tenor(day)
            fair = (static[k] + 18 * np.log1p(tenor) + market_f + shock
                    + sector_f[SECTORS.index(bond.sector)] + issuer_f[issuer_of[k]]) / 1e4
            fair = max(fair, 0.001)
            noise_bps = (4 + 14 / (1 + 3 * liquidity[k])) * rng.standard_t(4)
            y = curve(tenor) + fair + noise_bps / 1e4
            trades.append(Trade(day, bond.bond_id, round(clean_price(bond.terms, day, y), 6)))
            truth[(day, bond.bond_id)] = fair
    return Market(bonds, trades, curves, truth)


def save_csv(m: Market, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)

    def write(name, header, rows):
        with open(folder / name, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)

    write("bonds.csv", ["bond_id", "issuer", "sector", "rating", "secured", "size_cr",
                        "coupon", "maturity", "frequency", "day_count"],
          [[b.bond_id, b.issuer, b.sector, b.rating, b.secured, b.size_cr, b.terms.coupon,
            b.terms.maturity, b.terms.frequency, b.terms.day_count] for b in m.bonds.values()])
    write("trades.csv", ["date", "bond_id", "clean_price"],
          [[t.day, t.bond_id, t.price] for t in m.trades])
    write("curve.csv", ["date", "tenor", "yield"],
          [[d, x, f"{c(x):.10f}"] for d, c in m.curves.items() for x in CURVE_TENORS])


def load_csv(folder: Path) -> Market:
    """Load user data. Malformed rows raise with file and line number."""
    def rows(name):
        with open(folder / name, newline="") as f:
            for line, row in enumerate(csv.DictReader(f), start=2):
                yield f"{name}:{line}", row

    bonds, trades, points = {}, [], {}
    where = "?"
    try:
        for where, r in rows("bonds.csv"):
            if r["bond_id"] in bonds:
                raise ValueError("duplicate bond_id")
            bonds[r["bond_id"]] = Bond(
                r["bond_id"], r["issuer"], r["sector"], r["rating"], int(r["secured"]),
                float(r["size_cr"]), Terms(float(r["coupon"]), date.fromisoformat(r["maturity"]),
                                           int(r["frequency"]), r["day_count"]))
        for where, r in rows("curve.csv"):
            points.setdefault(date.fromisoformat(r["date"]), []).append(
                (float(r["tenor"]), float(r["yield"])))
        for where, r in rows("trades.csv"):
            day, price = date.fromisoformat(r["date"]), float(r["clean_price"])
            if r["bond_id"] not in bonds:
                raise ValueError(f"unknown bond_id {r['bond_id']}")
            if not 0 < price < 1000:
                raise ValueError("clean_price must be in (0, 1000)")
            if day not in points:
                raise ValueError(f"no curve for {day}")
            if day >= bonds[r["bond_id"]].terms.maturity:
                raise ValueError("trade on or after maturity")
            trades.append(Trade(day, r["bond_id"], price))
    except (KeyError, ValueError) as e:
        raise ValueError(f"{where}: {e}") from e
    curves = {d: Curve.fit(*zip(*p)) for d, p in points.items()}
    trades.sort(key=lambda t: (t.day, t.bond_id, t.price))
    return Market(bonds, trades, curves, {})
