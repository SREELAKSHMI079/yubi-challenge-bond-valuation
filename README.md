# Illiquid Bond Valuation with Calibrated Uncertainty

Yubi Engineering Campus Challenge, Problem Statement 2.

Prices bonds that rarely trade and returns a point price, an 80% or 90% interval for
the **next trade price**, a confidence grade and the evidence behind it.

## One command

```bash
make run                                              # venv + pinned install + tests + demo
# or
docker build -t illiquid . && docker run --rm illiquid
```

Needs Python 3.12+ (developed on 3.13). The demo writes `out/report.html`,
`out/metrics.json` and `out/sample_data/`.

## Value your own data

```bash
PYTHONPATH=src .venv/bin/python -m illiquid.cli price --data DIR [--bond ID] [--date YYYY-MM-DD] [--level 0.8|0.9]
make benchmark                                        # 5 seeds + 10x scale test
```

`DIR` must hold:

| File | Columns |
|---|---|
| `bonds.csv` | bond_id, issuer, sector, rating, secured, size_cr, coupon, maturity, frequency, day_count |
| `trades.csv` | date, bond_id, clean_price |
| `curve.csv` | date, tenor, yield |

Rates are decimals. `rating`: AAA, AA, A, BBB, BB, B. `sector`: NBFC, BANK, INFRA, POWER,
MFG, REALTY. `day_count`: 30/360, ACT/365F, ACT/360, ACT/ACT. `frequency`: 1, 2, 4, 12.
Fitting needs at least 30 trading days and 1,000 trades. Bad rows are rejected with
file and line number.

## Execution flow

```
CSV -> validate -> price->yield solver -> spread over Nelson-Siegel government curve
    -> ridge structural prior -> point-in-time evidence state (anchor)
    -> boosted correction -> boosted error scale -> grouped adaptive conformal
    -> spread interval -> price interval + grade + warnings
```

| Module | Role |
|---|---|
| `bondmath.py` | day counts, schedules, price/yield, duration |
| `curve.py` | government curve |
| `data.py` | records, CSV validation, synthetic market |
| `features.py` | evidence state, no look-ahead |
| `conformal.py` | split conformal and online adaptation |
| `engine.py` | fit, predict, observe, value |
| `evaluate.py` | walk-forward metrics and latency |

## Limits

All benchmarks use **synthetic data**; they show the method works under the simulator's
assumptions, not on a real market. Bullet fixed-coupon bonds only: no calls, puts,
amortisation, floaters or holiday calendars.
