"""Empirical proof of core pricing invariants, numerical parity, and determinism."""

from concurrent.futures import ThreadPoolExecutor
from datetime import date
from decimal import Decimal

import numpy as np

from src.conventions import DayCountConvention, Frequency
from src.data_gen import build_default_market, generate_sample_portfolio
from src.pricer_exact import evaluate_bond_exact
from src.pricer_vectorized import (
    prepare_batch,
    price_batch_from_curve,
    price_batch_from_yields,
)
from src.term_sheet import BondTermSheet, OptionExercise


def test_par_bond_invariant_on_coupon_date() -> None:
    """When YTM == coupon_rate on a regular coupon date, clean price == 100 exactly."""
    for dcc in (DayCountConvention.ACT_ACT_ICMA, DayCountConvention.THIRTY_360_US):
        term = BondTermSheet(
            bond_id=f"PAR-{dcc.name}",
            issue_date=date(2026, 6, 15),
            maturity_date=date(2036, 6, 15),
            coupon_rate=Decimal("0.0750"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=dcc,
        )
        res = evaluate_bond_exact(term, date(2026, 6, 15), ytm_override=Decimal("0.0750"))
        assert abs(res.clean_price - Decimal("100")) < Decimal("1e-9")
        assert res.accrued_interest == Decimal("0")


def test_price_yield_strict_monotonicity_and_convexity() -> None:
    """Higher yield strictly lowers price; midpoint price < average of endpoint prices (convexity)."""
    term = BondTermSheet(
        bond_id="MONO-1",
        issue_date=date(2025, 1, 15),
        maturity_date=date(2035, 1, 15),
        coupon_rate=Decimal("0.0800"),
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_365F,
    )
    settle = date(2026, 6, 15)
    y_lo, y_mid, y_hi = Decimal("0.05"), Decimal("0.08"), Decimal("0.11")
    p_lo = evaluate_bond_exact(term, settle, ytm_override=y_lo).dirty_price
    p_mid = evaluate_bond_exact(term, settle, ytm_override=y_mid).dirty_price
    p_hi = evaluate_bond_exact(term, settle, ytm_override=y_hi).dirty_price

    assert p_lo > p_mid > p_hi
    # Jensen's inequality for strictly convex P(y)
    assert p_mid < (p_lo + p_hi) / Decimal("2")


def test_ytm_price_round_trip_and_taylor_greeks_parity() -> None:
    """Clean -> YTM -> Price round-trips; finite-difference shift matches Duration + Convexity."""
    term = BondTermSheet(
        bond_id="ROUND-1",
        issue_date=date(2024, 8, 1),
        maturity_date=date(2034, 8, 1),
        coupon_rate=Decimal("0.0825"),
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_365F,
    )
    settle = date(2026, 6, 15)
    base = evaluate_bond_exact(term, settle, clean_price_override=Decimal("102.345678"))
    re_priced = evaluate_bond_exact(term, settle, ytm_override=base.ytm)
    assert abs(re_priced.clean_price - base.clean_price) < Decimal("1e-8")
    assert abs(base.dirty_price - (base.clean_price + base.accrued_interest)) <= Decimal("1e-9")

    # Finite-difference check against Taylor 2nd-order expansion: dP/P ~= -D_mod*dy + 0.5*C*dy^2
    dy = Decimal("0.0010")  # +10 bps
    p_up = evaluate_bond_exact(term, settle, ytm_override=base.ytm + dy).dirty_price
    p_dn = evaluate_bond_exact(term, settle, ytm_override=base.ytm - dy).dirty_price
    fd_mod_dur = (p_dn - p_up) / (Decimal("2") * base.dirty_price * dy)
    fd_conv = (p_up + p_dn - Decimal("2") * base.dirty_price) / (base.dirty_price * dy * dy)
    assert abs(fd_mod_dur - base.modified_duration) < Decimal("1e-4")
    assert abs(fd_conv - base.convexity) < Decimal("1e-2")


def test_callable_bond_ytw_invariant() -> None:
    """Yield-to-Worst must never exceed YTM or any YTC."""
    term = BondTermSheet(
        bond_id="CALL-1",
        issue_date=date(2025, 6, 15),
        maturity_date=date(2033, 6, 15),
        coupon_rate=Decimal("0.095"),
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
        call_schedule=(
            OptionExercise(exercise_date=date(2028, 6, 15), strike_price=Decimal("101"), option_type="CALL"),
            OptionExercise(exercise_date=date(2030, 6, 15), strike_price=Decimal("100"), option_type="CALL"),
        ),
    )
    # Trading at a premium: call will be exercised -> YTW == YTC < YTM
    res = evaluate_bond_exact(term, date(2026, 6, 15), clean_price_override=Decimal("109.50"))
    assert res.ytc is not None
    assert res.ytw <= res.ytm
    assert res.ytw == min(res.ytm, res.ytc)


def test_exact_vs_vectorized_parity_on_heterogeneous_portfolio() -> None:
    """Vectorized NumPy engine matches 50-digit Decimal engine within 1e-8 across 120 varied bonds."""
    val_date = date(2026, 6, 15)
    market = build_default_market(val_date)
    portfolio = generate_sample_portfolio(n_bonds=120, seed=99, valuation_date=val_date)

    exact_res = [evaluate_bond_exact(t, val_date, market=market) for t in portfolio]
    batch = prepare_batch(portfolio, val_date, market=market)
    vec_res = price_batch_from_curve(batch, market=market, solve_ytm=True)

    for i, ex in enumerate(exact_res):
        assert abs(vec_res.dirty_price[i] - float(ex.dirty_price)) < 1e-8
        assert abs(vec_res.clean_price[i] - float(ex.clean_price)) < 1e-8
        assert abs(vec_res.ytm[i] - float(ex.ytm)) < 1e-8
        assert abs(vec_res.modified_duration[i] - float(ex.modified_duration)) < 1e-6


def test_permutation_and_concurrency_determinism() -> None:
    """Batch shuffling and concurrent multi-thread evaluation produce bit-identical valuations."""
    val_date = date(2026, 6, 15)
    market = build_default_market(val_date)
    portfolio = generate_sample_portfolio(n_bonds=60, seed=123, valuation_date=val_date)

    batch_fwd = prepare_batch(portfolio, val_date, market=market)
    res_fwd = price_batch_from_yields(batch_fwd, np.full(60, 0.075))

    rev_portfolio = list(reversed(portfolio))
    batch_rev = prepare_batch(rev_portfolio, val_date, market=market)
    res_rev = price_batch_from_yields(batch_rev, np.full(60, 0.075))

    np.testing.assert_allclose(res_fwd.dirty_price, res_rev.dirty_price[::-1], rtol=0.0, atol=1e-13)

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(evaluate_bond_exact, t, val_date, market) for t in portfolio[:20]]
        parallel_prices = [f.result().dirty_price for f in futures]
    serial_prices = [evaluate_bond_exact(t, val_date, market).dirty_price for t in portfolio[:20]]
    assert parallel_prices == serial_prices
