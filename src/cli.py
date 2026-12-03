"""One-command execution routine, throughput benchmarks, and server launcher."""

from __future__ import annotations

import argparse
from datetime import date
from decimal import Decimal
import json
from pathlib import Path
import sys
import time
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from src.conventions import DayCountConvention, Frequency
from src.data_gen import (
    build_default_market,
    default_institutional_demand_segments,
    generate_sample_portfolio,
)
from src.elasticity import solve_market_clearing
from src.market_data import MarketSnapshot
from src.pricer_exact import evaluate_bond_exact
from src.pricer_vectorized import (
    prepare_batch,
    price_batch_from_curve,
    price_batch_from_yields,
)
from src.term_sheet import BondTermSheet


def run_end_to_end(output_path: Path = Path("output/evaluation_report.json")) -> dict[str, Any]:
    """Execute end-to-end pricing, parity verification, stress tests, and demand clearing."""
    val_date = date(2026, 6, 15)
    market = build_default_market(val_date)
    n_parity = 250
    portfolio = generate_sample_portfolio(n_bonds=n_parity, seed=42, valuation_date=val_date)

    # 1. Exact 50-digit Decimal valuation
    exact_times_ms: list[float] = []
    exact_results = []
    t0 = time.perf_counter()
    for term in portfolio:
        ts = time.perf_counter()
        res = evaluate_bond_exact(term, val_date, market=market)
        exact_times_ms.append((time.perf_counter() - ts) * 1000.0)
        exact_results.append(res)
    exact_total_s = max(time.perf_counter() - t0, 1e-9)

    # 2. Vectorized NumPy batch valuation
    t_prep0 = time.perf_counter()
    batch = prepare_batch(portfolio, val_date, market=market)
    prep_s = time.perf_counter() - t_prep0

    t_vec0 = time.perf_counter()
    vec_res = price_batch_from_curve(batch, market=market, solve_ytm=True)
    vec_total_s = max(time.perf_counter() - t_vec0, 1e-9)

    # 3. Verify Exact vs Vectorized numerical parity & Clean=Dirty-Accrued invariant
    exact_dirty = np.array([float(r.dirty_price) for r in exact_results], dtype=np.float64)
    exact_clean = np.array([float(r.clean_price) for r in exact_results], dtype=np.float64)
    exact_ytm = np.array([float(r.ytm) for r in exact_results], dtype=np.float64)
    exact_dur = np.array([float(r.modified_duration) for r in exact_results], dtype=np.float64)

    max_dirty_err = float(np.max(np.abs(vec_res.dirty_price - exact_dirty)))
    max_clean_err = float(np.max(np.abs(vec_res.clean_price - exact_clean)))
    max_ytm_err = float(np.max(np.abs(vec_res.ytm - exact_ytm)))
    max_dur_err = float(np.max(np.abs(vec_res.modified_duration - exact_dur)))
    max_identity_err = float(
        np.max(np.abs(vec_res.clean_price - (vec_res.dirty_price - vec_res.accrued_interest)))
    )

    # 4. High-throughput 10,000-bond vectorized valuation benchmark
    large_n = 10_000
    large_portfolio = generate_sample_portfolio(n_bonds=large_n, seed=101, valuation_date=val_date)
    t_lprep0 = time.perf_counter()
    large_batch = prepare_batch(large_portfolio, val_date, market=market)
    large_prep_s = time.perf_counter() - t_lprep0

    yields_probe = np.full(large_n, 0.078, dtype=np.float64)
    _ = price_batch_from_yields(large_batch, yields_probe)
    pass_times_ms: list[float] = []
    for _ in range(15):
        tp = time.perf_counter()
        _ = price_batch_from_yields(large_batch, yields_probe)
        pass_times_ms.append((time.perf_counter() - tp) * 1000.0)

    t_lcurve0 = time.perf_counter()
    large_curve_res = price_batch_from_curve(large_batch, market=market, solve_ytm=True)
    large_curve_s = max(time.perf_counter() - t_lcurve0, 1e-9)

    # 5. Curve stress scenarios on the 10k-bond book
    base_mv = float(np.sum(large_curve_res.market_value))
    scenarios = {
        "parallel_+100bp": market.benchmark_curve.shifted(parallel_bps=100.0),
        "parallel_-100bp": market.benchmark_curve.shifted(parallel_bps=-100.0),
        "bear_steepener_+50bp": market.benchmark_curve.shifted(parallel_bps=25.0, twist_bps=50.0),
        "butterfly_+40bp": market.benchmark_curve.shifted(butterfly_bps=40.0),
    }
    stress_summary: dict[str, dict[str, float]] = {}
    for name, stressed_curve in scenarios.items():
        s_mkt = MarketSnapshot(
            valuation_date=val_date,
            benchmark_curve=stressed_curve,
            credit_spreads_bps=market.credit_spreads_bps,
            index_curve=market.index_curve,
        )
        s_res = price_batch_from_curve(large_batch, market=s_mkt, solve_ytm=False)
        s_mv = float(np.sum(s_res.market_value))
        stress_summary[name] = {
            "portfolio_mv": round(s_mv, 2),
            "pnl_delta": round(s_mv - base_mv, 2),
            "pnl_pct": round(((s_mv - base_mv) / base_mv) * 100.0, 4) if base_mv else 0.0,
        }

    # 6. Primary Issuance Price Elasticity & Market Clearing
    flagship_bond = BondTermSheet(
        bond_id="YUBI-CORP-AAPLUS-2031",
        currency="INR",
        face_value=Decimal("100000"),
        issue_date=date(2026, 6, 15),
        maturity_date=date(2031, 6, 15),
        coupon_rate=Decimal("0.0790"),
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_365F,
        rating="AA+",
    )
    segments = default_institutional_demand_segments(fair_yield=0.0785)
    clearing = solve_market_clearing(
        flagship_bond,
        settlement_date=val_date,
        supply_notional=500_000_000.0,
        segments=segments,
    )

    parity_summary: dict[str, float] = {
        "max_dirty_price_diff": max_dirty_err,
        "max_clean_price_diff": max_clean_err,
        "max_ytm_diff": max_ytm_err,
        "max_mod_duration_diff": max_dur_err,
        "max_clean_dirty_accrued_identity_err": max_identity_err,
        "vec_prep_seconds": round(prep_s, 4),
        "vec_solve_seconds": round(vec_total_s, 4),
    }

    exact_summary: dict[str, float] = {
        "total_seconds": round(exact_total_s, 4),
        "throughput_bonds_per_sec": round(n_parity / exact_total_s, 1),
        "p50_ms": round(float(np.percentile(exact_times_ms, 50)), 4),
        "p95_ms": round(float(np.percentile(exact_times_ms, 95)), 4),
        "p99_ms": round(float(np.percentile(exact_times_ms, 99)), 4),
    }

    median_pass_ms = max(float(np.median(pass_times_ms)), 1e-6)
    vec_summary: dict[str, float] = {
        "schedule_prep_seconds": round(large_prep_s, 4),
        "yield_pricing_p50_ms": round(float(np.percentile(pass_times_ms, 50)), 4),
        "yield_pricing_p95_ms": round(float(np.percentile(pass_times_ms, 95)), 4),
        "yield_pricing_throughput_bonds_per_sec": round(large_n / (median_pass_ms / 1000.0), 1),
        "curve_price_plus_ytm_seconds": round(large_curve_s, 4),
        "curve_price_plus_ytm_throughput_bonds_per_sec": round(large_n / large_curve_s, 1),
        "base_portfolio_mv": round(base_mv, 2),
    }

    clearing_summary: dict[str, Any] = {
        "bond_id": clearing.bond_id,
        "supply_notional": clearing.supply_notional,
        "clearing_clean_price": round(clearing.clearing_clean_price, 6),
        "clearing_ytm_pct": round(clearing.clearing_ytm * 100.0, 4),
        "oversubscription_at_par": round(clearing.oversubscription_at_par, 3),
        "point_price_elasticity": round(clearing.point_price_elasticity, 4),
        "arc_price_elasticity_50bp": round(clearing.arc_price_elasticity_50bp, 4),
        "yield_elasticity": round(clearing.yield_elasticity, 4),
        "issuer_proceeds": round(clearing.issuer_proceeds, 2),
        "optimal_revenue_clean_price": round(clearing.optimal_revenue_clean_price, 6),
        "optimal_revenue_proceeds": round(clearing.optimal_revenue_proceeds, 2),
        "segment_allocations": {k: round(v, 2) for k, v in clearing.segment_allocations.items()},
    }

    report: dict[str, Any] = {
        "valuation_date": val_date.isoformat(),
        "parity_check_n": n_parity,
        "parity_metrics": parity_summary,
        "exact_engine_n250": exact_summary,
        "vectorized_engine_n10000": vec_summary,
        "stress_scenarios": stress_summary,
        "demand_elasticity_clearing": clearing_summary,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=" * 72)
    print("YUBI HIGH-PRECISION BOND PRICING & DEMAND ELASTICITY ENGINE")
    print("=" * 72)
    print(f"Parity Verification ({n_parity} heterogeneous bonds: Fixed/Step/FRN/Amort/Callable/Zero)")
    print(f"  Max |Dirty_vec - Dirty_exact| : {max_dirty_err:.3e}")
    print(f"  Max |YTM_vec   - YTM_exact|   : {max_ytm_err:.3e}")
    print(f"  Max |Clean - (Dirty-Accrued)| : {max_identity_err:.3e}")
    print("-" * 72)
    print(
        f"Exact Decimal Engine (N={n_parity}): "
        f"{exact_summary['throughput_bonds_per_sec']} bonds/sec "
        f"(p50={exact_summary['p50_ms']} ms, p99={exact_summary['p99_ms']} ms)"
    )
    print(
        f"Vectorized NumPy Engine (N={large_n}, prepped): "
        f"{vec_summary['yield_pricing_throughput_bonds_per_sec']:,.0f} bonds/sec "
        f"(p50={vec_summary['yield_pricing_p50_ms']} ms)"
    )
    print(
        f"Vectorized Curve + YTM Solve (N={large_n}): "
        f"{vec_summary['curve_price_plus_ytm_throughput_bonds_per_sec']:,.0f} bonds/sec "
        f"({large_curve_s:.4f}s)"
    )
    print("-" * 72)
    print("Stress Test Portfolio PnL (N=10,000):")
    for sc, vals in stress_summary.items():
        print(f"  {sc:22s}: PnL = {vals['pnl_delta']:+18,.2f} ({vals['pnl_pct']:+.4f}%)")
    print("-" * 72)
    print(f"Primary Issuance Clearing ({clearing.bond_id}, Supply=500M):")
    print(
        f"  Clearing Clean Price : {clearing.clearing_clean_price:.4f} "
        f"(YTM = {clearing.clearing_ytm * 100:.4f}%)"
    )
    print(
        f"  Point Elasticity Ed  : {clearing.point_price_elasticity:.4f} "
        f"(Arc 50bp = {clearing.arc_price_elasticity_50bp:.4f})"
    )
    print(
        f"  Optimal Offer Price  : {clearing.optimal_revenue_clean_price:.4f} "
        f"(Proceeds = {clearing.optimal_revenue_proceeds:,.2f})"
    )
    print(f"Report written to {output_path}")
    return report


def run_benchmark(sizes: list[int]) -> None:
    """Run multi-scale throughput and latency percentile benchmark."""
    val_date = date(2026, 6, 15)
    market = build_default_market(val_date)
    print("Size\tPrep(s)\tPriceYield_p50(ms)\tThroughput(bonds/s)\tCurve+YTM(s)")
    for n in sizes:
        terms = generate_sample_portfolio(n_bonds=n, seed=7 + n, valuation_date=val_date)
        t0 = time.perf_counter()
        batch = prepare_batch(terms, val_date, market=market)
        prep_s = time.perf_counter() - t0

        y = np.full(n, 0.078, dtype=np.float64)
        _ = price_batch_from_yields(batch, y)
        lat_ms: list[float] = []
        for _ in range(10):
            ts = time.perf_counter()
            _ = price_batch_from_yields(batch, y)
            lat_ms.append((time.perf_counter() - ts) * 1000.0)
        p50_ms = max(float(np.percentile(lat_ms, 50)), 1e-6)
        tp = n / (p50_ms / 1000.0)

        tc = time.perf_counter()
        _ = price_batch_from_curve(batch, market=market, solve_ytm=True)
        curve_s = time.perf_counter() - tc
        print(f"{n}\t{prep_s:.4f}\t{p50_ms:.4f}\t\t{tp:,.0f}\t\t\t{curve_s:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="yubi-pricer",
        description="Yubi High-Precision Bond Pricing & Demand Elasticity Engine",
    )
    sub = parser.add_subparsers(dest="command")

    run_p = sub.add_parser("run", help="Run end-to-end sample evaluation and invariant checks.")
    run_p.add_argument("--output", type=Path, default=Path("output/evaluation_report.json"))

    bench_p = sub.add_parser("benchmark", help="Run multi-scale throughput benchmarks.")
    bench_p.add_argument("--sizes", type=int, nargs="+", default=[1000, 10000, 50000])

    serve_p = sub.add_parser("serve", help="Start FastAPI server and interactive UI.")
    serve_p.add_argument("--host", default="127.0.0.1")
    serve_p.add_argument("--port", type=int, default=8000)

    args = parser.parse_args()
    if args.command in (None, "run"):
        out = getattr(args, "output", Path("output/evaluation_report.json"))
        run_end_to_end(out)
    elif args.command == "benchmark":
        run_benchmark(args.sizes)
    elif args.command == "serve":
        import uvicorn

        uvicorn.run("src.api:app", host=args.host, port=args.port, reload=False)
if __name__ == "__main__":
    main()
