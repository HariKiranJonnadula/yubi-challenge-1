# Yubi Engineering Campus Challenge — Problem 1: High-Precision Bond Pricing Engine

A deterministic, dual-tier fixed-income pricing, risk analytics, and primary/secondary **Price Elasticity of Demand** clearing engine built for the **Yubi Engineering Campus Challenge**.

## Architecture & Execution Flow

1. **Conventions & Calendars (`src/conventions.py`)**: Exact `Decimal` day-count fractions (`ACT/360`, `ACT/365F`, `ACT/ACT_ISDA`, `ACT/ACT_ICMA`, `30/360_US`, `30E/360`, `30E/360_ISDA`), End-of-Month rules, and business-day adjustment (`UNADJUSTED`, `FOLLOWING`, `MODIFIED_FOLLOWING`, `PRECEDING`, `MODIFIED_PRECEDING`) across `INDIA_FIMMDA`, `US_SIFMA`, and `TARGET` calendars.
2. **Term-Sheet & Schedule Engine (`src/term_sheet.py`, `src/schedule.py`)**: Pydantic-validated term sheets supporting fixed bullet, step-up/step-down, amortizing/sinkable, zero-coupon, floating-rate (collar cap/floor + forward curve projection), callable/putable options, short/long front/back stubs, and ex-dividend settlement.
3. **Market Data & Stress Curves (`src/market_data.py`)**: Monotone PCHIP log-discount-factor yield curve (`YieldCurve`) with flat-forward extrapolation, rating credit spreads, and deterministic parallel, twist/steepener, and butterfly shocks.
4. **Dual Pricing Engines (`src/pricer_exact.py`, `src/pricer_vectorized.py`)**:
   - **Reference Exact Engine**: 50-digit `decimal.Decimal` pricing, safeguarded log-price Newton-Raphson + bisection YTM/YTC/YTP/YTW, Z-spread, G-spread, Macaulay/Modified/Effective Duration, Convexity, and DV01.
   - **High-Throughput Batch Engine**: Structure-of-Arrays (`PreparedBatch`) contiguous `float64` NumPy matrix valuation achieving **100k–131k bonds/sec** with `< 5e-11` dirty-price parity against the 50-digit reference engine.
5. **Price Elasticity of Demand & Clearing (`src/elasticity.py`)**: Multi-cohort institutional demand curves (logistic reservation-yield + isoelastic price cohorts), market-clearing equilibrium solver (`D(P*) = Supply`), point & 50 bp arc price elasticities, yield elasticity, pro-rata allocations, revenue-maximizing issuance price, and bounded nonlinear least-squares calibration.
6. **CLI, FastAPI & Interactive UI (`src/cli.py`, `src/api.py`)**: One-command pipeline runner, multi-scale benchmark tool, REST API (`/v1/price`, `/v1/price/batch`, `/v1/elasticity/clear`, `/v1/stress-test`), and interactive HTML/SVG Workbench at `/`.

## Repository Structure

```text
yubi-challenge-1/
├── README.md
├── SUBMISSION.md
├── Dockerfile
├── pyproject.toml
├── docker/
│   ├── Dockerfile.api
│   └── compose.yml
├── src/
│   ├── __init__.py
│   ├── conventions.py
│   ├── term_sheet.py
│   ├── schedule.py
│   ├── market_data.py
│   ├── pricer_exact.py
│   ├── pricer_vectorized.py
│   ├── elasticity.py
│   ├── data_gen.py
│   ├── api.py
│   └── cli.py
└── tests/
    ├── test_conventions.py
    ├── test_schedule.py
    ├── test_pricing_invariants.py
    ├── test_elasticity.py
    └── test_api_and_adversarial.py
```

## One-Command Execution Routine

Run end-to-end valuation, exact-vs-vectorized parity verification, 10,000-bond stress tests, and primary issuance demand clearing in under 25 seconds:

```bash
docker build -t yubi-bond-pricer:1.0.0 . && docker run --rm yubi-bond-pricer:1.0.0
```

Or run directly in Python (with pinned dependencies from `pyproject.toml`):

```bash
pip install ".[dev]" && python -m src.cli run
```

### Additional Commands

```bash
# Run full automated unit, edge-case, and invariant test suite
python -m pytest

# Run multi-scale throughput benchmarks (1k, 10k, 50k bonds)
python -m src.cli benchmark --sizes 1000 10000 50000

# Launch FastAPI REST API + Interactive Web UI at http://127.0.0.1:8000
python -m src.cli serve --host 127.0.0.1 --port 8000

# Or run the API container via Docker Compose
docker compose -f docker/compose.yml up --build pricer-api
```
