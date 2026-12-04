"""Point-in-time evidence state. O(1) update and lookup per bond.

All evidence is a residual (observed spread minus structural prior). A bond's own old
print is re-based by how far the market factor has moved since, which gives the
"anchor": the best simple estimate of today's residual. The model learns a
correction to that anchor.

The state only ever holds trades from days strictly before the one being priced.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

import numpy as np

from .data import RATINGS, SECTORS, Bond

NEVER = 9999.0
MARKET_SMOOTHING = 0.3
BOND_SMOOTHING = 0.5
HALF_LIVES = {"issuer": 10.0, "peer": 7.0, "sector": 7.0}


def static_features(b: Bond, day: date) -> list[float]:
    tenor = b.tenor(day)
    return ([float(b.rating == r) for r in RATINGS] + [float(b.sector == s) for s in SECTORS]
            + [math.log1p(tenor), tenor, float(b.secured), math.log(b.size_cr), b.terms.coupon * 100])


class _Decayed:
    """Exponentially time-decayed mean of residuals."""
    __slots__ = ("total", "weight", "last")

    def __init__(self):
        self.total = self.weight = 0.0
        self.last = None

    def add(self, day: date, value: float, half_life: float):
        if self.last is not None:
            k = 0.5 ** ((day - self.last).days / half_life)
            self.total *= k
            self.weight *= k
        self.total += value
        self.weight += 1.0
        self.last = day

    def read(self, day: date, half_life: float) -> tuple[float, float, float]:
        """(mean shrunk toward 0, effective evidence weight, age in days)."""
        if self.last is None:
            return 0.0, 0.0, NEVER
        age = (day - self.last).days
        w = self.weight * 0.5 ** (age / half_life)
        mean = self.total / self.weight
        return mean * w / (w + 0.25), w, float(age)


@dataclass
class _BondMemory:
    last: float       # last observed residual
    smooth: float     # smoothed residual, expressed at market level `market`
    market: float     # market factor after the bond's last trading day
    day: date
    count: int
    spread: float     # last observed spread (used by the baseline)


class EvidenceState:
    def __init__(self):
        self.bonds: dict[str, _BondMemory] = {}
        self.cells: dict[tuple, _Decayed] = {}
        self.market: float | None = None

    @staticmethod
    def _keys(b: Bond):
        return {"issuer": b.issuer, "peer": (b.sector, b.rating), "sector": b.sector}

    def ages(self, b: Bond, day: date) -> tuple[float, float]:
        """Days since the bond and its issuer last traded (NEVER if they have not)."""
        mem = self.bonds.get(b.bond_id)
        issuer = self.cells.get(("issuer", b.issuer))
        return (float((day - mem.day).days) if mem else NEVER,
                float((day - issuer.last).days) if issuer else NEVER)

    def features(self, b: Bond, day: date, mask_bond: bool = False) -> tuple[list[float], float]:
        """Return (evidence features, anchor residual)."""
        market = self.market or 0.0
        mem = None if mask_bond else self.bonds.get(b.bond_id)
        if mem:
            drift = market - mem.market
            own = [mem.last + drift, mem.smooth + drift, float((day - mem.day).days), float(mem.count)]
        else:
            own = [0.0, 0.0, NEVER, 0.0]
        shared = []
        for level, key in self._keys(b).items():
            cell = self.cells.get((level, key))
            shared += cell.read(day, HALF_LIVES[level]) if cell else (0.0, 0.0, NEVER)
        issuer_mean, issuer_w, peer_mean = shared[0], shared[1], shared[3]
        anchor = own[1] if mem else issuer_mean if issuer_w else peer_mean
        return own + shared + [market, anchor], anchor

    def observe(self, day: date, bonds: list[Bond], spreads, residuals):
        """Absorb one full day of prints (order within the day does not matter much)."""
        if not bonds:
            return
        level = float(np.median(residuals))
        self.market = level if self.market is None else (
            self.market + MARKET_SMOOTHING * (level - self.market))
        for b, s, r in zip(bonds, spreads, residuals):
            r, mem = float(r), self.bonds.get(b.bond_id)
            smooth = r if mem is None else (
                BOND_SMOOTHING * r + (1 - BOND_SMOOTHING) * (mem.smooth + self.market - mem.market))
            self.bonds[b.bond_id] = _BondMemory(r, smooth, self.market, day,
                                                (mem.count if mem else 0) + 1, float(s))
            for name, key in self._keys(b).items():
                self.cells.setdefault((name, key), _Decayed()).add(day, r, HALF_LIVES[name])


def row(state: EvidenceState, b: Bond, day: date, mask_bond: bool = False) -> tuple[np.ndarray, float]:
    evidence, anchor = state.features(b, day, mask_bond)
    return np.array(static_features(b, day) + evidence), anchor
