# Submission Header: Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration

Candidate Name: Sreelakshmi A

Institution & Roll Identifier: VIT Bhopal University | 23BAI11083
GitHub Repository Link: https://github.com/SREELAKSHMI079/yubi-challenge-bond-valuation

Target Commit Hash: 6453119089ca628d0bf9312776aafd53d439325e


## 1. Problem Definition
Most corporate bonds trade rarely. A last price may be months old, so a valuation needs both a number and an honest statement of how wrong it may be. Output: price, 80/90% interval for the next trade price, grade and evidence.

## 2. Solution Approach with Use Case
Use case: a desk values a bond that last traded 80 days ago.
1. Load term sheets, trades and government curve (CSV).
2. Convert prices to spreads over the curve.
3. Estimate structural spread, then re-base the bond's last print by market movement since.
4. Learn a correction and an error scale.
5. Return price, interval, grade, warnings.

Trade-offs: gradient boosting over deep models (small tabular data, CPU, reproducible); conformal prediction over Gaussian errors (no distribution assumption, handles heavy tails); synthetic data since no real feed was available.

## 3. User Interface Design
CLI (`demo`, `price` with JSON output, `benchmark`) and a static HTML table with colour-coded confidence. Never-traded bonds are always graded LOW.

## 4. System Architecture & Technical Approach
spread s = yield(price) − curve(tenor)
ŝ = ridge prior + anchor + boosted correction
anchor = own smoothed residual + market change since last print (fallback: issuer, then peer evidence)
score = |s − ŝ| / σ̂(x); interval = ŝ ± q·σ̂

- Chronological 60/20/20 split: point model, scale model, calibration.
- Separate calibrators for fresh (≤5 days), stale and never-traded bonds. Cold start is calibrated by hiding bond history.
- Adaptive conformal inference: α ← α + γ(target − daily miss rate), γ = 0.05, rolling 1,500 scores.
- Price interval comes from inverting the spread interval; price is monotone in yield, so coverage carries over.
- Hash maps give O(1) evidence lookup. Safeguarded Newton solves yields.

## 5. Invariants, Concurrency & Edge Conditions
Tested invariants: no look-ahead (changing future prices leaves earlier quotes identical); low ≤ price ≤ high; 80% interval inside 90%; deterministic refits; price–yield round trip on 500 random term sheets.

Adversarial cases: fat-finger print (winsorised at 8σ̂ before entering live evidence), unseen issuer, out-of-range terms, malformed CSV, past as-of date, matured bond, insufficient data.

Single-threaded; one writer applies whole days in order. No concurrent-write safety is claimed.

## 6. Empirical Benchmarks
Environment: Linux, 2 vCPU, Python 3.13. Simulator: 80 issuers, 500 days, 60 trades/day, heavy-tailed noise, 60 bp spread shock inside the test window. Last 20% of days, walk-forward, mean ± std over seeds 0–4. Design was tuned on seeds 100–102.

| Spread MAE (bp) | |
|---|---|
| This model | **11.4 ± 0.7** |
| Last-trade carry-forward | 13.7 ± 0.5 |
| Ridge matrix pricing | 66.5 ± 6.2 |

Price MAE: 0.40 points.

| Coverage | 80% target | 90% target |
|---|---|---|
| Static conformal | 70.5% | 82.3% |
| Adaptive (ours) | **79.8%** | **90.0%** |

| Group | 90% coverage | Width (bp) |
|---|---|---|
| Fresh | 90.1% | 46 |
| Stale | 89.8% | 72 |
| Never traded | **80.7%** (about 32 trades per seed) | 79 |

Seed 7 demo: single quote p50 about 3 ms, p99 under 6 ms; batch above 60k spreads/s.

## 7. Trade-Offs & Scalability Limits
- Adaptive intervals are wider (52 vs 40 bp) to restore coverage; Winkler score improves only slightly (72.1 vs 73.3).
- Outlier winsorising slows reaction to genuine jumps.
- Coverage is empirical and long-run, not guaranteed per bond or under regime change. Cold-start under-covers.
- Fit takes 6 s at 24k trades, 52 s at 240k. Bottleneck: Python loops for yield solving and feature building. Remedy: vectorise or compile the solver, cache spreads, update state incrementally, retrain offline, shard serving by sector with a shared market factor.
- Not supported: optionality, amortisation, floaters, holiday calendars, model persistence.

## 8. AI Assistance Audit Log
Tool: Claude (Anthropic) generated the code, tests and this draft.

1. **Flawed point model.** The first version regressed on the ridge residual using shrunk, time-decayed means. It scored 15.1 bp, worse than last-trade (13.6 bp, seed 7). Diagnosis: shrinkage diluted the bond's own signal, market moves since the last print were ignored, and trees approximate pass-through relationships poorly. Fix: explicit drift-adjusted anchor, with boosting learning only the correction.
2. **Misleading confidence.** A never-traded bond was graded HIGH because its interval was narrow, although that group under-covers. Fix: cap at LOW, with a regression test.
