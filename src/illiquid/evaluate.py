"""Walk-forward evaluation against baselines, plus latency measurement."""
from __future__ import annotations

import time

import numpy as np

from .bondmath import clean_price
from .data import Market
from .engine import LEVELS, ValuationEngine, group_by_day, observed_spread
from .features import NEVER


def split(m: Market, test_frac: float = 0.2) -> tuple[Market, list]:
    days = group_by_day(m.trades)
    cut = int((1 - test_frac) * len(days))
    train = [t for _, ts in days[:cut] for t in ts]
    return Market(m.bonds, train, m.curves, m.truth), days[cut:]


def walk_forward(m: Market, seed: int = 0, adapt: bool = True) -> dict:
    train, test = split(m)
    engine = ValuationEngine(seed=seed, adapt=adapt).fit(train)
    engine.market = m
    cols = {k: [] for k in ("actual", "model", "prior", "last", "price_err", "age", "truth_err")}
    hits = {lv: [] for lv in LEVELS}
    widths = {lv: [] for lv in LEVELS}
    winkler = []
    for day, trades in test:
        bonds = [m.bonds[t.bond_id] for t in trades]
        spread, _, half = engine.predict_spreads(bonds, day)  # before seeing today
        actual = np.array([observed_spread(m, t) for t in trades])
        prior = engine._prior(bonds, day)
        for i, (t, b) in enumerate(zip(trades, bonds)):
            cols["actual"].append(actual[i])
            cols["model"].append(spread[i])
            cols["prior"].append(prior[i])
            cols["last"].append(mem.spread if (mem := engine.state.bonds.get(b.bond_id)) else prior[i])
            y = m.curves[day](b.tenor(day)) + spread[i]
            cols["price_err"].append(abs(clean_price(b.terms, day, y) - t.price))
            cols["age"].append(engine.state.ages(b, day)[0])
            if (day, b.bond_id) in m.truth:
                cols["truth_err"].append(abs(spread[i] - m.truth[(day, b.bond_id)]))
        for lv in LEVELS:
            miss = np.abs(actual - spread) - half[lv]
            hits[lv].extend(miss <= 0)
            widths[lv].extend(2 * half[lv] * 1e4)
            if lv == 0.90:
                winkler.extend((2 * half[lv] + (2 / 0.10) * np.maximum(miss, 0)) * 1e4)
        engine.observe_day(day, trades)

    c = {k: np.array(v) for k, v in cols.items()}
    mae = lambda name: float(np.mean(np.abs(c["actual"] - c[name])) * 1e4)
    buckets = {"traded<=5d": c["age"] <= 5, "stale>5d": (c["age"] > 5) & (c["age"] < NEVER),
               "never_traded": c["age"] == NEVER}
    out = {
        "n_train": len(train.trades), "n_test": len(c["actual"]),
        "mae_bps": {"model": mae("model"), "matrix_prior": mae("prior"), "last_trade": mae("last")},
        "price_mae": float(c["price_err"].mean()),
        "coverage": {str(lv): float(np.mean(hits[lv])) for lv in LEVELS},
        "width_bps": {str(lv): float(np.mean(widths[lv])) for lv in LEVELS},
        "winkler90_bps": float(np.mean(winkler)),
        "by_liquidity": {
            name: {"n": int(mask.sum()),
                   "coverage90": float(np.mean(np.array(hits[0.90])[mask])),
                   "width90_bps": float(np.mean(np.array(widths[0.90])[mask])),
                   "mae_bps": float(np.mean(np.abs(c["actual"] - c["model"])[mask]) * 1e4)}
            for name, mask in buckets.items() if mask.any()},
    }
    if len(c["truth_err"]):
        out["mae_vs_true_fair_bps"] = float(c["truth_err"].mean() * 1e4)
    return out


def latency(engine: ValuationEngine, bonds: list, day, n: int = 300) -> dict:
    engine.value(bonds[0], day)  # warm up
    times = []
    for i in range(n):
        t0 = time.perf_counter()
        engine.value(bonds[i % len(bonds)], day)
        times.append((time.perf_counter() - t0) * 1000)
    batch = (bonds * (20000 // len(bonds) + 1))[:20000]
    t0 = time.perf_counter()
    engine.predict_spreads(batch, day)
    return {"single_p50_ms": float(np.percentile(times, 50)),
            "single_p99_ms": float(np.percentile(times, 99)),
            "batch_spreads_per_s": float(len(batch) / (time.perf_counter() - t0))}
