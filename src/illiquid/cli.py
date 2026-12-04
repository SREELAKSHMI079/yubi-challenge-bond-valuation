"""Command line interface: demo | price | benchmark."""
from __future__ import annotations

import argparse
import html
import json
import sys
import time
from dataclasses import asdict
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from .data import load_csv, save_csv, simulate
from .engine import ValuationEngine
from .evaluate import latency, split, walk_forward


def next_business_day(d: date) -> date:
    d += timedelta(days=1)
    while d.weekday() >= 5:
        d += timedelta(days=1)
    return d


def pick_examples(engine, market, day, n=8):
    """Spread examples across the liquidity range, from stalest to freshest."""
    live = [b for b in market.bonds.values() if b.terms.maturity > day]
    live.sort(key=lambda b: (-engine.state.ages(b, day)[0], b.bond_id))
    return [live[int(i)] for i in np.linspace(0, len(live) - 1, min(n, len(live)))]


def write_html(path: Path, valuations, metrics):
    rows = "".join(
        f"<tr><td>{html.escape(v.bond_id)}</td><td>{v.price:.3f}</td>"
        f"<td>{v.low:.3f} – {v.high:.3f}</td><td>{v.spread_bps:.0f}</td>"
        f"<td class='{v.confidence}'>{v.confidence}</td><td>{html.escape(v.evidence)}</td>"
        f"<td>{html.escape('; '.join(v.warnings))}</td></tr>" for v in valuations)
    path.write_text(
        "<!doctype html><meta charset='utf-8'><title>Valuation desk</title><style>"
        "body{font:14px system-ui;margin:24px}table{border-collapse:collapse}"
        "td,th{border:1px solid #ccc;padding:6px 10px;text-align:left}"
        ".HIGH{background:#d8f3dc}.MEDIUM{background:#fff3bf}.LOW{background:#ffd6d6}</style>"
        "<h1>Illiquid bond valuations (90% interval for the next trade price)</h1>"
        "<table><tr><th>Bond</th><th>Price</th><th>90% interval</th><th>Spread bps</th>"
        f"<th>Confidence</th><th>Evidence</th><th>Warnings</th></tr>{rows}</table>"
        f"<h2>Walk-forward metrics</h2><pre>{html.escape(json.dumps(metrics, indent=2))}</pre>",
        encoding="utf-8")


def print_table(valuations):
    print(f"{'BOND':<10}{'PRICE':>9}{'LOW90':>9}{'HIGH90':>9}{'SPRD':>6}  {'CONF':<7}EVIDENCE")
    for v in valuations:
        print(f"{v.bond_id:<10}{v.price:>9.3f}{v.low:>9.3f}{v.high:>9.3f}{v.spread_bps:>6.0f}"
              f"  {v.confidence:<7}{v.evidence}")


def cmd_demo(args):
    t0 = time.perf_counter()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    save_csv(simulate(seed=args.seed), out / "sample_data")
    market = load_csv(out / "sample_data")  # exercise the same path as user data
    market.truth = simulate(seed=args.seed).truth
    print(f"bonds={len(market.bonds)} trades={len(market.trades)} seed={args.seed}")

    adaptive = walk_forward(market, adapt=True)
    static = walk_forward(market, adapt=False)
    metrics = {"adaptive": adaptive, "static_conformal": {k: static[k] for k in ("coverage", "width_bps", "winkler90_bps")}}
    print(json.dumps(metrics, indent=2))

    engine = ValuationEngine().fit(market)
    day = next_business_day(engine.last_day)
    valuations = [engine.value(b, day) for b in pick_examples(engine, market, day)]
    print(f"\nValuations as of {day}")
    print_table(valuations)
    metrics["latency"] = latency(engine, [b for b in market.bonds.values() if b.terms.maturity > day], day)
    print("\nlatency:", json.dumps(metrics["latency"]))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    write_html(out / "report.html", valuations, metrics)
    print(f"\nreport: {out/'report.html'}   total {time.perf_counter()-t0:.1f}s")


def cmd_price(args):
    market = load_csv(Path(args.data))
    engine = ValuationEngine().fit(market)
    day = date.fromisoformat(args.date) if args.date else next_business_day(engine.last_day)
    ids = args.bond or list(market.bonds)
    unknown = [i for i in ids if i not in market.bonds]
    if unknown:
        raise ValueError(f"unknown bond_id: {unknown}")
    vals = [engine.value(market.bonds[i], day, args.level) for i in ids
            if market.bonds[i].terms.maturity > day]
    print(json.dumps([asdict(v) for v in vals], indent=2, default=str))


def cmd_benchmark(args):
    runs = []
    for seed in range(args.seeds):
        m = simulate(seed=seed)
        runs.append({"adaptive": walk_forward(m), "static": walk_forward(m, adapt=False)})
        print(f"seed {seed} done", file=sys.stderr)

    def agg(fn):
        v = np.array([fn(r) for r in runs])
        return f"{v.mean():.3f} +/- {v.std():.3f}"

    summary = {f"mae_bps_{k}": agg(lambda r: r["adaptive"]["mae_bps"][k])
               for k in ("model", "matrix_prior", "last_trade")}
    summary["price_mae"] = agg(lambda r: r["adaptive"]["price_mae"])
    summary["mae_vs_true_fair_bps"] = agg(lambda r: r["adaptive"]["mae_vs_true_fair_bps"])
    for mode in ("adaptive", "static"):
        for lv in ("0.8", "0.9"):
            summary[f"{mode}_coverage_{lv}"] = agg(lambda r: r[mode]["coverage"][lv])
        summary[f"{mode}_width90_bps"] = agg(lambda r: r[mode]["width_bps"]["0.9"])
        summary[f"{mode}_winkler90"] = agg(lambda r: r[mode]["winkler90_bps"])
    for b in ("traded<=5d", "stale>5d", "never_traded"):
        for k in ("n", "coverage90", "width90_bps", "mae_bps"):
            summary[f"{b}_{k}"] = agg(lambda r: r["adaptive"]["by_liquidity"][b][k])
    scale = {}
    for mult in (1, 10):
        m = simulate(seed=0, trades_per_day=60 * mult)
        t0 = time.perf_counter()
        ValuationEngine().fit(split(m)[0])
        scale[f"{mult}x"] = {"trades": len(split(m)[0].trades), "fit_s": round(time.perf_counter() - t0, 1)}
    print(json.dumps({"seeds": args.seeds, "summary": summary, "scale": scale}, indent=2))


def main(argv=None):
    p = argparse.ArgumentParser(prog="illiquid")
    sub = p.add_subparsers(required=True)
    d = sub.add_parser("demo", help="end-to-end run on sample data")
    d.add_argument("--seed", type=int, default=7)
    d.add_argument("--out", default="out")
    d.set_defaults(fn=cmd_demo)
    q = sub.add_parser("price", help="value bonds from your own CSVs")
    q.add_argument("--data", required=True)
    q.add_argument("--bond", action="append")
    q.add_argument("--date")
    q.add_argument("--level", type=float, default=0.90, choices=[0.80, 0.90])
    q.set_defaults(fn=cmd_price)
    b = sub.add_parser("benchmark", help="multi-seed benchmark and 10x scale test")
    b.add_argument("--seeds", type=int, default=5)
    b.set_defaults(fn=cmd_benchmark)
    args = p.parse_args(argv)
    try:
        args.fn(args)
    except (ValueError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
