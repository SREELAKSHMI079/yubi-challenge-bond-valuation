"""Valuation engine: structural prior -> evidence-aware boosting -> calibrated interval."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from .bondmath import clean_price, modified_duration, yield_from_price
from .conformal import AdaptiveConformal
from .data import Bond, Market, Trade
from .features import NEVER, EvidenceState, row, static_features

LEVELS = (0.80, 0.90)
MIN_SIGMA = 1e-4  # 1 bp floor keeps normalised scores finite
GROUPS = ("fresh", "stale", "never")
FRESH_DAYS = 5
OUTLIER_SIGMAS = 8.0


@dataclass
class Valuation:
    bond_id: str
    day: date
    price: float
    low: float
    high: float
    level: float
    spread_bps: float
    spread_low_bps: float
    spread_high_bps: float
    duration: float
    confidence: str
    evidence: str
    warnings: list[str]


def observed_spread(m: Market, t: Trade) -> float:
    b = m.bonds[t.bond_id]
    return yield_from_price(b.terms, t.day, t.price) - m.curves[t.day](b.tenor(t.day))


def group_by_day(trades):
    days: dict[date, list[Trade]] = {}
    for t in sorted(trades, key=lambda t: (t.day, t.bond_id, t.price)):
        days.setdefault(t.day, []).append(t)
    return sorted(days.items())


class ValuationEngine:
    def __init__(self, seed: int = 0, adapt: bool = True):
        self.seed, self.adapt = seed, adapt
        self.state = EvidenceState()
        self.fitted = False

    def _gbm(self, loss):
        return HistGradientBoostingRegressor(
            loss=loss, max_iter=200, learning_rate=0.05, max_leaf_nodes=31,
            min_samples_leaf=60, l2_regularization=1.0, early_stopping=False,
            random_state=self.seed)

    def fit(self, m: Market) -> "ValuationEngine":
        """Chronological split by day: 60% point model, 20% scale model, 20% calibration."""
        days = group_by_day(m.trades)
        if len(days) < 30 or len(m.trades) < 1000:
            raise ValueError("need at least 30 trading days and 1000 trades to fit")
        self.market = m
        cut1, cut2 = int(0.6 * len(days)), int(0.8 * len(days))

        first = [t for _, ts in days[:cut1] for t in ts]
        Xs = np.array([static_features(m.bonds[t.bond_id], t.day) for t in first])
        ys = np.array([observed_spread(m, t) for t in first])
        self.mean, self.std = Xs.mean(0), Xs.std(0) + 1e-9
        self.prior = Ridge(alpha=1.0).fit((Xs - self.mean) / self.std, ys)
        self.low_support, self.high_support = Xs.min(0), Xs.max(0)

        rng = np.random.default_rng(self.seed)
        # "warm" rows use all evidence; "cold" rows hide the bond's own history so the
        # model and calibrator learn how uncertain a never-traded bond really is.
        data = {kind: {k: [] for k in ("X", "target", "seg", "group")} for kind in ("warm", "cold")}
        self.state = EvidenceState()
        for i, (day, ts) in enumerate(days):
            seg = 0 if i < cut1 else 1 if i < cut2 else 2
            bonds = [m.bonds[t.bond_id] for t in ts]
            spreads = np.array([observed_spread(m, t) for t in ts])
            priors = self._prior(bonds, day)
            # Build every row for the day BEFORE observing any of that day's trades.
            for b, s, p in zip(bonds, spreads, priors):
                for kind, mask in (("warm", False), ("cold", True)):
                    if mask and seg < 2 and rng.random() > 0.1:
                        continue
                    x, anchor = row(self.state, b, day, mask)
                    d = data[kind]
                    d["X"].append(x)
                    d["target"].append((s - p - anchor) * 1e4)  # bps
                    d["seg"].append(seg)
                    d["group"].append("never" if mask else self.group(b, day))
            self.state.observe(day, bonds, spreads, spreads - priors)

        warm, cold = ({k: np.array(v) for k, v in data[kind].items()} for kind in ("warm", "cold"))

        def part(seg):
            return tuple(np.concatenate([warm[k][warm["seg"] == seg], cold[k][cold["seg"] == seg]])
                         for k in ("X", "target"))

        X0, y0 = part(0)
        self.point = self._gbm("absolute_error").fit(X0, y0)
        X1, y1 = part(1)
        self.scale = self._gbm("absolute_error").fit(X1, np.abs(y1 - self.point.predict(X1)))

        scores = {}
        for d in (warm, cold):
            cal = d["seg"] == 2
            s = (np.abs(d["target"][cal] - self.point.predict(d["X"][cal])) / 1e4) / self._sigma(d["X"][cal])
            for g, v in zip(d["group"][cal], s):
                scores.setdefault(str(g), []).append(float(v))
        pooled = [v for g in ("fresh", "stale") for v in scores.get(g, [])]
        self.calibrators = {}
        for g in GROUPS:
            own = scores.get(g, [])
            for lv in LEVELS:
                self.calibrators[g, lv] = AdaptiveConformal(
                    own if len(own) >= 100 else pooled, 1 - lv, adapt=self.adapt)
        self.last_day = days[-1][0]
        self.fitted = True
        return self

    def group(self, b: Bond, day: date) -> str:
        """Evidence-quality group; each has its own conformal calibrator."""
        age = self.state.ages(b, day)[0]
        return "never" if age == NEVER else "fresh" if age <= FRESH_DAYS else "stale"

    def _prior(self, bonds, day):
        Xs = np.array([static_features(b, day) for b in bonds])
        return self.prior.predict((Xs - self.mean) / self.std)

    def _sigma(self, X):
        return np.maximum(self.scale.predict(X) / 1e4, MIN_SIGMA)

    def predict_spreads(self, bonds: list[Bond], day: date):
        """Return (spread, sigma, {level: half_width}) using only past evidence."""
        if not self.fitted:
            raise RuntimeError("fit() first")
        if day < self.last_day:
            raise ValueError(f"as-of date {day} precedes last observed trade day {self.last_day}")
        rows = [row(self.state, b, day) for b in bonds]
        X = np.array([x for x, _ in rows])
        anchor = np.array([a for _, a in rows])
        spread = self._prior(bonds, day) + anchor + self.point.predict(X) / 1e4
        sigma = self._sigma(X)
        groups = [self.group(b, day) for b in bonds]
        # Quantiles are made non-decreasing in level so intervals always nest.
        q = {g: np.maximum.accumulate([self.calibrators[g, lv].quantile() for lv in LEVELS])
             for g in set(groups)}
        return spread, sigma, {lv: np.array([q[g][i] for g in groups]) * sigma
                               for i, lv in enumerate(LEVELS)}

    def observe_day(self, day: date, trades: list[Trade]):
        """Score the intervals against today's prints, then absorb the prints."""
        if day <= self.last_day:
            raise ValueError("days must be observed once, in increasing order")
        bonds = [self.market.bonds[t.bond_id] for t in trades]
        spread, sigma, _ = self.predict_spreads(bonds, day)
        actual = np.array([observed_spread(self.market, t) for t in trades])
        scores = np.abs(actual - spread) / sigma
        groups = np.array([self.group(b, day) for b in bonds])
        for (g, _), cal in self.calibrators.items():
            mine = scores[groups == g].tolist()
            cal.update(mine, cal.quantile())
        # Fat-finger guard: calibration scores the raw print, but what enters the
        # evidence state is winsorised so one bad print cannot drag later quotes.
        absorbed = np.clip(actual, spread - OUTLIER_SIGMAS * sigma, spread + OUTLIER_SIGMAS * sigma)
        self.state.observe(day, bonds, absorbed, absorbed - self._prior(bonds, day))
        self.last_day = day

    def value(self, bond: Bond, day: date, level: float = 0.90) -> Valuation:
        if level not in LEVELS:
            raise ValueError(f"level must be one of {LEVELS}")
        if day not in self.market.curves:
            known = [d for d in self.market.curves if d <= day]
            if not known:
                raise ValueError("no government curve on or before the as-of date")
            curve_day = max(known)
        else:
            curve_day = day
        curve = self.market.curves[curve_day]
        spread, _, widths = self.predict_spreads([bond], day)
        s, half = float(spread[0]), float(widths[level][0])
        base = curve(bond.tenor(day))
        y = base + s
        # Price falls as yield rises, so the interval ends swap.
        price = clean_price(bond.terms, day, y)
        low = clean_price(bond.terms, day, y + half)
        high = clean_price(bond.terms, day, y - half)

        bond_age, issuer_age = self.state.ages(bond, day)
        notes = []
        if bond_age == NEVER:
            notes.append("bond has never traded: priced from issuer/peer evidence")
        if issuer_age == NEVER:
            notes.append("issuer has never traded: structural and peer evidence only")
        x = np.array(static_features(bond, day))
        if np.any(x < self.low_support - 1e-9) or np.any(x > self.high_support + 1e-9):
            notes.append("terms outside training range: coverage not guaranteed")
        if curve_day != day:
            notes.append(f"stale government curve from {curve_day}")
        # Confidence grade = interval half-width in price points.
        width = (high - low) / 2
        grade = "HIGH" if width < 0.75 else "MEDIUM" if width < 1.75 else "LOW"
        # A never-traded bond is under-covered in benchmarks, so it is never graded above LOW.
        if bond_age == NEVER or any("outside" in n for n in notes):
            grade = "LOW"
        evidence = ("never traded" if bond_age == NEVER else f"last trade {int(bond_age)}d ago")
        return Valuation(bond.bond_id, day, price, low, high, level, s * 1e4,
                         (s - half) * 1e4, (s + half) * 1e4,
                         modified_duration(bond.terms, day, y), grade, evidence, notes)


