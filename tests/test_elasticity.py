"""Tests for price elasticity of demand, market clearing equilibrium, and calibration."""

from datetime import date
from decimal import Decimal

import numpy as np
import pytest

from src.conventions import DayCountConvention, Frequency
from src.data_gen import default_institutional_demand_segments
from src.elasticity import (
    calibrate_isoelastic_demand,
    evaluate_aggregate_demand,
    solve_market_clearing,
)
from src.term_sheet import BondTermSheet


def _sample_bond() -> BondTermSheet:
    return BondTermSheet(
        bond_id="ELAST-BOND-1",
        face_value=Decimal("100"),
        issue_date=date(2026, 6, 15),
        maturity_date=date(2031, 6, 15),
        coupon_rate=Decimal("0.0790"),
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_365F,
    )


def test_demand_monotonicity_and_negative_elasticity() -> None:
    """Aggregate demand strictly decreases with price; point elasticity Ed < 0 everywhere."""
    bond = _sample_bond()
    settle = date(2026, 6, 15)
    segments = default_institutional_demand_segments(fair_yield=0.0785)

    prices = [96.0, 98.0, 100.0, 102.0, 104.0]
    demands = []
    for p in prices:
        q, dq_dp, dq_dy, _ = evaluate_aggregate_demand(bond, settle, p, segments)
        assert dq_dp < 0.0
        assert dq_dy > 0.0
        ed = (p / q) * dq_dp
        assert ed < 0.0
        demands.append(q)

    assert demands == sorted(demands, reverse=True)


def test_market_clearing_equilibrium_and_supply_shock_monotonicity() -> None:
    """Clearing satisfies D(P*) == Supply, sum(alloc) == filled, and higher supply lowers P*."""
    bond = _sample_bond()
    settle = date(2026, 6, 15)
    segments = default_institutional_demand_segments(fair_yield=0.0785)

    clr_low_sup = solve_market_clearing(bond, settle, 350_000_000.0, segments)
    clr_mid_sup = solve_market_clearing(bond, settle, 600_000_000.0, segments)
    clr_hi_sup = solve_market_clearing(bond, settle, 900_000_000.0, segments)

    for clr in (clr_low_sup, clr_mid_sup, clr_hi_sup):
        assert clr.is_fully_subscribed
        assert abs(clr.demand_at_clearing - clr.supply_notional) < 1e-2
        assert abs(sum(clr.segment_allocations.values()) - clr.supply_notional) < 1e-2
        assert clr.point_price_elasticity < 0.0
        assert clr.yield_elasticity > 0.0

    # Law of supply and demand: expanding supply lowers clearing price & raises clearing yield
    assert clr_low_sup.clearing_clean_price > clr_mid_sup.clearing_clean_price > clr_hi_sup.clearing_clean_price
    assert clr_low_sup.clearing_ytm < clr_mid_sup.clearing_ytm < clr_hi_sup.clearing_ytm


def test_undersubscribed_issuance_hits_price_floor() -> None:
    """When supply exceeds maximum total demand, clearing stops at floor without crashing."""
    bond = _sample_bond()
    settle = date(2026, 6, 15)
    segments = default_institutional_demand_segments()
    clr = solve_market_clearing(bond, settle, 5_000_000_000.0, segments, min_clean_price=80.0)
    assert not clr.is_fully_subscribed
    assert clr.clearing_clean_price == pytest.approx(80.0)
    assert sum(clr.segment_allocations.values()) == pytest.approx(clr.demand_at_clearing)


def test_isoelastic_calibration_recovers_out_of_sample_parameters() -> None:
    """Bounded nonlinear least-squares recovers ground-truth demand elasticity under noise."""
    rng = np.random.default_rng(7)
    prices = np.linspace(92.0, 108.0, 25)
    true_q0, true_eps = 250.0, 3.8
    noisy_q = true_q0 * ((prices / 100.0) ** (-true_eps)) * (1.0 + rng.normal(0.0, 0.01, size=len(prices)))
    est_q0, est_eps = calibrate_isoelastic_demand(prices, noisy_q, ref_price=100.0)
    assert abs(est_q0 - true_q0) < 5.0
    assert abs(est_eps - true_eps) < 0.25
    assert est_eps > 0.0
