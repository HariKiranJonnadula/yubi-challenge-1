"""Price elasticity of demand modeling, order-book calibration, and clearing solver."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Literal, Sequence

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from scipy.optimize import brentq, least_squares, minimize_scalar

from src.pricer_exact import (
    _compounding_frequency,
    build_discounted_flows,
    price_from_yield_decimal,
    solve_ytm_decimal,
)
from src.schedule import compute_accrued_interest, generate_cash_flows
from src.term_sheet import BondTermSheet


class DemandSegment(BaseModel):
    """Investor cohort demand curve parameterized by reservation yield or isoelasticity."""

    model_config = ConfigDict(frozen=True)

    segment_name: str = Field(min_length=1, max_length=64)
    model_type: Literal["LOGISTIC_YIELD", "ISOELASTIC_PRICE"] = "LOGISTIC_YIELD"
    max_demand_notional: float = Field(gt=0.0)
    # Logistic yield params: Q(y) = Q_max / (1 + exp(-steepness * (y - fair_yield)))
    fair_yield: float = Field(default=0.075, ge=-0.05, le=0.50)
    yield_sensitivity: float = Field(default=450.0, gt=0.0)
    # Isoelastic price params: Q(P) = min(Q_max, ref_demand * (P / ref_price)^(-elasticity))
    ref_price: float = Field(default=100.0, gt=0.0)
    ref_demand_notional: float = Field(default=100.0, gt=0.0)
    price_elasticity: float = Field(default=3.5, gt=0.0)


@dataclass(frozen=True, slots=True)
class ClearingResult:
    """Market-clearing equilibrium and elasticity diagnostics for an issuance/auction."""

    bond_id: str
    supply_notional: float
    clearing_clean_price: float
    clearing_dirty_price: float
    clearing_ytm: float
    demand_at_clearing: float
    oversubscription_at_par: float
    point_price_elasticity: float
    arc_price_elasticity_50bp: float
    yield_elasticity: float
    issuer_proceeds: float
    optimal_revenue_clean_price: float
    optimal_revenue_proceeds: float
    is_fully_subscribed: bool
    segment_allocations: dict[str, float]


def _clean_price_to_ytm_and_deriv(
    term: BondTermSheet,
    settlement_date: date,
    clean_price: float,
) -> tuple[float, float, float]:
    """Return `(dirty_price, ytm, dy_dP)` for a given clean price."""
    schedule = generate_cash_flows(term, valuation_date=settlement_date)
    accrued = float(compute_accrued_interest(term, settlement_date, schedule)) * (
        100.0 / float(term.face_value)
    )
    flows = build_discounted_flows(term, settlement_date, schedule)
    freq = _compounding_frequency(term)
    dirty_dec = Decimal(str(clean_price + accrued))
    ytm_dec = solve_ytm_decimal(flows, dirty_dec, freq)
    _, dp_dy, _ = price_from_yield_decimal(flows, ytm_dec, freq)
    dy_dp = 1.0 / float(dp_dy) if dp_dy != 0 else -1.0
    return float(dirty_dec), float(ytm_dec), dy_dp


def evaluate_aggregate_demand(
    term: BondTermSheet,
    settlement_date: date,
    clean_price: float,
    segments: Sequence[DemandSegment],
) -> tuple[float, float, float, dict[str, float]]:
    """Compute `(total_demand, dQ_dP, dQ_dy, per_segment_Q)` at `clean_price`."""
    if clean_price <= 0.0:
        raise ValueError("clean_price must be positive")
    _, ytm, dy_dp = _clean_price_to_ytm_and_deriv(term, settlement_date, clean_price)

    total_q = 0.0
    dq_dp_total = 0.0
    dq_dy_total = 0.0
    per_seg: dict[str, float] = {}

    for seg in segments:
        if seg.model_type == "LOGISTIC_YIELD":
            z = np.clip(-seg.yield_sensitivity * (ytm - seg.fair_yield), -60.0, 60.0)
            sig = 1.0 / (1.0 + float(np.exp(z)))
            q = seg.max_demand_notional * sig
            dq_dy = seg.max_demand_notional * seg.yield_sensitivity * sig * (1.0 - sig)
            dq_dp = dq_dy * dy_dp
        else:
            raw_q = seg.ref_demand_notional * ((clean_price / seg.ref_price) ** (-seg.price_elasticity))
            if raw_q >= seg.max_demand_notional:
                q = seg.max_demand_notional
                dq_dp = 0.0
            else:
                q = raw_q
                dq_dp = -seg.price_elasticity * q / clean_price
            dq_dy = dq_dp / dy_dp if dy_dp != 0.0 else 0.0

        per_seg[seg.segment_name] = q
        total_q += q
        dq_dp_total += dq_dp
        dq_dy_total += dq_dy

    return total_q, dq_dp_total, dq_dy_total, per_seg


def solve_market_clearing(
    term: BondTermSheet,
    settlement_date: date,
    supply_notional: float,
    segments: Sequence[DemandSegment],
    min_clean_price: float = 60.0,
    max_clean_price: float = 140.0,
) -> ClearingResult:
    """Solve deterministically for equilibrium clearing price, elasticities, and allocations."""
    if supply_notional <= 0.0:
        raise ValueError("supply_notional must be strictly positive")
    if not segments:
        raise ValueError("At least one DemandSegment is required")
    if min_clean_price >= max_clean_price or min_clean_price <= 0.0:
        raise ValueError("Invalid price search bracket")

    q_par, _, _, _ = evaluate_aggregate_demand(term, settlement_date, 100.0, segments)
    oversub_par = q_par / supply_notional

    q_low, _, _, _ = evaluate_aggregate_demand(term, settlement_date, min_clean_price, segments)
    q_high, _, _, _ = evaluate_aggregate_demand(term, settlement_date, max_clean_price, segments)

    if q_low < supply_notional:
        # Undersubscribed even at minimum price floor
        p_star = min_clean_price
        fully_sub = False
    elif q_high > supply_notional:
        # Oversubscribed even at maximum price ceiling
        p_star = max_clean_price
        fully_sub = True
    else:
        p_star = float(
            brentq(
                lambda p: evaluate_aggregate_demand(term, settlement_date, p, segments)[0]
                - supply_notional,
                min_clean_price,
                max_clean_price,
                xtol=1e-14,
                rtol=1e-14,
            )
        )
        fully_sub = True

    dirty_star, ytm_star, _ = _clean_price_to_ytm_and_deriv(term, settlement_date, p_star)
    q_star, dq_dp, dq_dy, per_seg = evaluate_aggregate_demand(
        term, settlement_date, p_star, segments
    )

    point_ed = (p_star / q_star) * dq_dp if q_star > 0.0 else 0.0
    yield_ey = (ytm_star / q_star) * dq_dy if q_star > 0.0 else 0.0

    # Symmetric arc elasticity across +/- 0.50 clean price delta
    dp = 0.50
    p_lo = max(1.0, p_star - dp)
    p_hi = p_star + dp
    q_lo_arc, _, _, _ = evaluate_aggregate_demand(term, settlement_date, p_lo, segments)
    q_hi_arc, _, _, _ = evaluate_aggregate_demand(term, settlement_date, p_hi, segments)
    avg_q = 0.5 * (q_lo_arc + q_hi_arc)
    avg_p = 0.5 * (p_lo + p_hi)
    arc_ed = ((q_hi_arc - q_lo_arc) / avg_q) / ((p_hi - p_lo) / avg_p) if avg_q > 0.0 else 0.0

    # Pro-rata allocation preserving sum(alloc) == filled_notional exactly
    filled = min(q_star, supply_notional)
    if q_star > 0.0:
        allocs = {k: filled * (v / q_star) for k, v in per_seg.items()}
    else:
        allocs = {k: 0.0 for k in per_seg}

    proceeds = p_star * filled / 100.0

    # Revenue-maximizing offer price P in [min_clean_price, max_clean_price]
    def _neg_revenue(p: float) -> float:
        q_p, _, _, _ = evaluate_aggregate_demand(term, settlement_date, p, segments)
        return -(p * min(q_p, supply_notional) / 100.0)

    opt_res = minimize_scalar(
        _neg_revenue, bounds=(min_clean_price, max_clean_price), method="bounded"
    )
    opt_price = float(opt_res.x)
    opt_proceeds = float(-opt_res.fun)

    return ClearingResult(
        bond_id=term.bond_id,
        supply_notional=supply_notional,
        clearing_clean_price=p_star,
        clearing_dirty_price=dirty_star,
        clearing_ytm=ytm_star,
        demand_at_clearing=q_star,
        oversubscription_at_par=oversub_par,
        point_price_elasticity=point_ed,
        arc_price_elasticity_50bp=arc_ed,
        yield_elasticity=yield_ey,
        issuer_proceeds=proceeds,
        optimal_revenue_clean_price=opt_price,
        optimal_revenue_proceeds=opt_proceeds,
        is_fully_subscribed=fully_sub,
        segment_allocations=allocs,
    )


def calibrate_isoelastic_demand(
    observed_prices: Sequence[float],
    observed_quantities: Sequence[float],
    ref_price: float = 100.0,
) -> tuple[float, float]:
    """Fit `(ref_demand, elasticity > 0)` from order-book snapshots with positivity guard."""
    p = np.asarray(observed_prices, dtype=np.float64)
    q = np.asarray(observed_quantities, dtype=np.float64)
    if len(p) != len(q) or len(p) < 2:
        raise ValueError("Need at least 2 (price, quantity) observations")
    if np.any(p <= 0.0) or np.any(q <= 0.0):
        raise ValueError("Prices and quantities must be strictly positive")

    def residuals(params: np.ndarray) -> np.ndarray:
        q0, eps = params
        pred = q0 * ((p / ref_price) ** (-eps))
        return pred - q

    x0 = np.array([float(np.mean(q)), 2.5], dtype=np.float64)
    res = least_squares(residuals, x0=x0, bounds=([1e-6, 1e-4], [np.inf, 100.0]))
    return float(res.x[0]), float(res.x[1])
