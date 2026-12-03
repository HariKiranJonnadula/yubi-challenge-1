Submission Header: Problem 1 – High-Precision Bond Pricing Engine
Candidate Name: Hari Kiran Jonnadula
Institution & Roll Identifier: [VIT | College Roll Number]
GitHub Repository Link: https://github.com/HariKiranJonnadula/yubi-challenge-1
Target Commit Hash: [Exact 7-to-40 character SHA]

## 1. Problem Definition
Institutional debt platforms like Yubi price thousands of heterogeneous fixed-income securities—bullets, amortizing, step-up, callable, zero-coupon, and floating-rate notes—across strict day-count conventions and holiday calendars while clearing primary issuances against investor demand curves. The challenge is guaranteeing **zero-drift financial arithmetic** alongside **high batch throughput** under out-of-sample term sheets and curve shocks.

## 2. Solution Approach with usecase
**User Flow (Issuance & Portfolio Risk Desk):**
1. Submit validated `BondTermSheet` definitions and `MarketSnapshot` curves.
2. Generate deterministic schedules applying calendar rolls, stubs, step-ups, amortization, and FRN caps/floors.
3. Price audit trades via the 50-digit `Decimal` reference engine (`evaluate_bond_exact`) or revalue 10,000+ bond portfolios via the vectorized engine (`price_batch_from_curve`).
4. Run primary book-building (`solve_market_clearing`) across investor cohorts (Banks, Mutual Funds, Insurance, HNI) to compute clearing price $P^*$, yield $y^*$, point/arc price elasticities, and revenue-maximizing offer price.
5. Stress-test portfolios under parallel, steepener, and butterfly curve shocks.

**Trade-Off Rationale:** Decoupling *schedule exactness* (`Decimal` in `pricer_exact.py`) from *matrix discounting* (`float64` Structure-of-Arrays tensors in `pricer_vectorized.py`) achieves sub-cent parity with >100k bonds/sec throughput.

## 3. User Interface Design wherever applicable
FastAPI serves a single-page interactive workbench at `/` (`src/api.py`) with term-sheet inputs (`ACT/365F`, `ACT/ACT_ICMA`, `30/360_US`, `ACT/360`), live KPI cards (Clean/Dirty Price, YTM, Modified Duration, DV01, Z-Spread, Clearing Price, Elasticity $E_d$), an SVG demand-vs-supply curve plot, and a cash-flow table.

## 4. System Architecture & Technical Approach
- **Conventions & Schedules (`src/conventions.py`, `src/schedule.py`):** 7 ISDA/FIMMDA day-count fractions, `MODIFIED_FOLLOWING` rolls over `INDIA_FIMMDA`/`US_SIFMA`/`TARGET`, EOM rules, short/long stubs, and ex-dividend negative accrued interest.
- **Yield Curve (`src/market_data.py`):** Monotone PCHIP interpolation on $\ln DF(t) = -r(t)t$ with flat-forward extrapolation, eliminating oscillatory negative forwards.
- **Pricing & Elasticity (`src/pricer_exact.py`, `src/pricer_vectorized.py`, `src/elasticity.py`):** YTM solved via safeguarded log-price Newton-Raphson + bisection. Vectorized pricing packs $N$ schedules into padded `(N, M_max)` arrays. Demand clearing combines logistic reservation-yield cohorts $Q_k(y(P))$ and isoelastic cohorts $Q_k(P)$ via `brentq` (`xtol=1e-14`), plus bounded nonlinear least squares (`least_squares`) for calibration.

## 5. Invariants, Concurrency & Edge Conditions
Verified across 24 automated `pytest` cases:
- **Exact/Vectorized Parity:** $|\text{Dirty}_{\text{vec}} - \text{Dirty}_{\text{exact}}| < 10^{-10}$, $|\text{Clean} - (\text{Dirty} - \text{Accrued})| = 0$.
- **Financial Invariants:** Par price $=100$ when $c=y$; strict price-yield monotonicity/convexity; YTM round-trip error $<10^{-8}$; finite-difference Taylor parity for Modified Duration & Convexity; $\text{YTW} \le \min(\text{YTM}, \text{YTC})$; 100% amortizing principal conservation.
- **Demand & Concurrency:** $E_d < 0$ everywhere, $\sum \text{alloc}_k = \min(D(P^*), S)$, permutation invariance, and bit-identical multi-threaded execution.
- **Edge Cases:** 1-day maturity, 100-year zero-coupon at $-1\%$ yield, ex-dividend windows, FRN collar bounds, and undersubscribed floors.

## 6. Empirical Benchmarks & Performance Metrics
Measured locally on Python 3.12 (`numpy==1.26.4`, `scipy==1.15.3`, synthetic Indian corporate/sovereign curve, `valuation_date=2026-06-15`):
- **Parity ($N=250$ heterogeneous bonds):** Max $|\Delta\text{Dirty}| = 4.989\times 10^{-11}$, Max $|\Delta\text{YTM}| = 4.957\times 10^{-13}$.
- **Exact Decimal Engine ($N=250$):** `19.8 bonds/sec` (`p50=24.77 ms`, `p99=272.01 ms`).
- **Vectorized Yield Pricing:** `127,415 bonds/sec` ($N=1\text{k}$, `p50=7.85 ms`), `100,113 bonds/sec` ($N=10\text{k}$, `p50=99.89 ms`), **`131,492 bonds/sec`** ($N=50\text{k}$, `p50=380.25 ms`) — **>5,000× speedup**.
- **Vectorized Curve + YTM Solve:** `0.4969 s` ($N=10\text{k}$, `20,126 bonds/sec`); `3.1017 s` ($N=50\text{k}$, `16,120 bonds/sec`).
- **10k-Bond Stress PnL:** `+100bp: -5.6540%`, `-100bp: +6.2358%` (positive convexity), `Bear Steepener +50bp: -2.2562%`, `Butterfly +40bp: +0.6826%`.
- **Demand Clearing (`YUBI-CORP-AAPLUS-2031`, 500M supply):** $P^*=100.5868$, $y^*=7.7562\%$, $E_d=-65.72$, Proceeds $=502.93\text{M}$.

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-Off:** Pre-compiling `Decimal` schedules trades $O(N\cdot M_{\max})$ padded memory for SIMD-contiguous matrix math.
- **10× Bottleneck:** At $N=50\text{k}$, Python schedule generation (`prepare_batch`) takes `30.50 s` vs. `0.38 s` for pricing (98.7% of wall time). At $500\text{k}$ bonds, Python date/Decimal allocation bottlenecks. **Remediation:** Cache immutable `PreparedBatch` Arrow tensors by term-sheet hash and offload `schedule.py` to Rust/Cython.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools Used:** Google Antigravity AI assistant (Gemini 4 Hydrogen) for scaffolding, code generation, and test authoring.
- **Bug Diagnosis & Fix:** Initial raw-price Newton-Raphson in `solve_ytm_decimal` ($f(y)=P(y)-P^*$) stalled on a 100-year zero-coupon bond at $-1\%$ yield ($P^*=272.69$), terminating at $y=-0.2016$ after 80 iterations. Diagnosis: near $y=-1$, $(1+y/2)^{-200}$ explodes to $\sim 10^{62}$, causing ill-conditioned gradients to crawl across the bracket. Fix: reformulated both `solve_ytm_decimal` and `solve_batch_ytm` in log-price space $g(y)=\ln P(y)-\ln P^*$ with $g'(y)=-D_{\text{mod}}(y)$ and 12-decimal yield quantization (`QUANT_12`), achieving quadratic convergence in $<6$ iterations.
