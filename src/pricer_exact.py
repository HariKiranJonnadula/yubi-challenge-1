"""Audit-grade 50-digit Decimal bond pricing, YTM/YTW, Z-spread, and risk Greeks."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from typing import Iterable

from src.conventions import DayCountConvention, Frequency, year_fraction
from src.market_data import MarketSnapshot, YieldCurve
from src.schedule import CashFlowEvent, compute_accrued_interest, generate_cash_flows
from src.term_sheet import BondTermSheet, OptionExercise

DECIMAL_PREC = 50
QUANT_12 = Decimal("0.000000000001")
QUANT_10 = Decimal("0.0000000001")
QUANT_8 = Decimal("0.00000001")


@dataclass(frozen=True, slots=True)
class DiscountedFlow:
    """Future cash flow paired with its exact periodic discounting exponent."""

    payment_date: date
    cash_flow_per_100: Decimal
    period_exponent: Decimal
    year_time: Decimal


@dataclass(frozen=True, slots=True)
class BondValuationResult:
    """Complete deterministic valuation and risk profile for a single bond."""

    bond_id: str
    settlement_date: date
    dirty_price: Decimal
    clean_price: Decimal
    accrued_interest: Decimal
    market_value: Decimal
    ytm: Decimal
    ytc: Decimal | None
    ytp: Decimal | None
    ytw: Decimal
    macaulay_duration: Decimal
    modified_duration: Decimal
    effective_duration: Decimal | None
    convexity: Decimal
    dv01: Decimal
    z_spread_bps: Decimal | None
    g_spread_bps: Decimal | None


def _compounding_frequency(term: BondTermSheet) -> int:
    """Return compounding periods per year (2 for zero-coupon BEY)."""
    return 2 if term.frequency == Frequency.ZERO else int(term.frequency)


def build_discounted_flows(
    term: BondTermSheet,
    settlement_date: date,
    schedule: tuple[CashFlowEvent, ...],
    cutoff_date: date | None = None,
    strike_override: Decimal | None = None,
) -> list[DiscountedFlow]:
    """Convert cash-flow schedule into future per-100 flows and exact exponents."""
    if settlement_date >= term.maturity_date:
        return []

    freq = _compounding_frequency(term)
    scale = Decimal("100") / term.face_value
    future_events = [cf for cf in schedule if cf.accrual_end > settlement_date]
    if cutoff_date is not None:
        future_events = [
            cf for cf in future_events if cf.accrual_start < cutoff_date
        ]
    if not future_events:
        return []

    flows: list[DiscountedFlow] = []
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC

        if term.frequency == Frequency.ZERO:
            cf = future_events[-1]
            t_end = cutoff_date or cf.accrual_end
            yr_t = year_fraction(settlement_date, t_end, term.day_count)
            exp = Decimal(freq) * yr_t
            amt = strike_override if strike_override is not None else cf.total_cash_flow * scale
            flows.append(DiscountedFlow(t_end, amt, exp, yr_t))
            return flows

        cumulative_exp = Decimal("0")
        cumulative_yr = Decimal("0")
        for idx, cf in enumerate(future_events):
            is_exercised_end = cutoff_date is not None and cf.accrual_end >= cutoff_date
            end_d = cutoff_date if is_exercised_end else cf.accrual_end
            start_d = settlement_date if idx == 0 and settlement_date > cf.accrual_start else cf.accrual_start

            seg_dcf = year_fraction(
                start_d,
                end_d,
                term.day_count,
                ref_start=cf.ref_start,
                ref_end=cf.ref_end,
                frequency=freq,
                is_maturity=cf.is_maturity,
            )

            if idx == 0 and settlement_date > cf.accrual_start:
                full_dcf = cf.day_count_fraction
                if full_dcf > 0:
                    frac_of_period = seg_dcf / full_dcf
                    # For regular periods this equals frac_of_period; for stubs it scales naturally
                    period_step = frac_of_period * (Decimal(freq) * full_dcf)
                    if term.day_count in (
                        DayCountConvention.ACT_ACT_ICMA,
                        DayCountConvention.THIRTY_360_US,
                        DayCountConvention.THIRTY_E_360,
                        DayCountConvention.THIRTY_E_360_ISDA,
                    ):
                        period_step = frac_of_period
                else:
                    period_step = Decimal(freq) * seg_dcf
            else:
                if (
                    not is_exercised_end
                    and term.day_count
                    in (
                        DayCountConvention.ACT_ACT_ICMA,
                        DayCountConvention.THIRTY_360_US,
                        DayCountConvention.THIRTY_E_360,
                        DayCountConvention.THIRTY_E_360_ISDA,
                    )
                    and abs(Decimal(freq) * cf.day_count_fraction - Decimal("1")) < Decimal("0.02")
                ):
                    period_step = Decimal("1")
                else:
                    period_step = Decimal(freq) * seg_dcf

            cumulative_exp += period_step
            cumulative_yr += seg_dcf

            if is_exercised_end and strike_override is not None:
                coupon_part = (
                    cf.notional_outstanding
                    * cf.annual_coupon_rate
                    * year_fraction(
                        cf.accrual_start,
                        end_d,
                        term.day_count,
                        ref_start=cf.ref_start,
                        ref_end=cf.ref_end,
                        frequency=freq,
                    )
                    * scale
                )
                amt = coupon_part + strike_override
            else:
                amt = cf.total_cash_flow * scale

            # Ex-dividend settlement skips the imminent coupon payment
            if idx == 0 and term.ex_dividend_days > 0:
                if (cf.accrual_end - settlement_date).days <= term.ex_dividend_days:
                    amt -= cf.coupon_amount * scale

            flows.append(DiscountedFlow(end_d, amt, cumulative_exp, cumulative_yr))
            if is_exercised_end:
                break

    return flows


def price_from_yield_decimal(
    flows: Iterable[DiscountedFlow],
    ytm: Decimal,
    freq: int,
) -> tuple[Decimal, Decimal, Decimal]:
    """Return `(dirty_price, dP_dy, d2P_dy2)` using 50-digit Decimal arithmetic."""
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        f_dec = Decimal(freq)
        base = Decimal("1") + ytm / f_dec
        if base <= Decimal("0"):
            raise ValueError(f"Yield {ytm} implies non-positive compounding base {base}")

        pv = Decimal("0")
        dp_dy = Decimal("0")
        d2p_dy2 = Decimal("0")

        for fl in flows:
            u = fl.period_exponent
            df = base ** (-u)
            pv_i = fl.cash_flow_per_100 * df
            pv += pv_i
            # d/dy (1 + y/f)^(-u) = -(u/f) * (1 + y/f)^(-u - 1)
            dp_dy -= pv_i * (u / (f_dec * base))
            d2p_dy2 += pv_i * (u * (u + Decimal("1")) / (f_dec * f_dec * base * base))

        return pv, dp_dy, d2p_dy2


def solve_ytm_decimal(
    flows: list[DiscountedFlow],
    target_dirty_price: Decimal,
    freq: int,
    initial_guess: Decimal = Decimal("0.07"),
    tol: Decimal = Decimal("1e-14"),
    max_iter: int = 80,
) -> Decimal:
    """Safeguarded log-price Newton-Raphson + bisection solver for exact YTM."""
    if not flows:
        return Decimal("0")
    if target_dirty_price <= Decimal("0"):
        raise ValueError("Target dirty price must be positive.")

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        f_dec = Decimal(freq)
        abs_min_lo = -f_dec + Decimal("0.0001")
        lo = max(abs_min_lo, Decimal("-0.50"))
        hi = Decimal("2.0")

        p_lo, _, _ = price_from_yield_decimal(flows, lo, freq)
        while p_lo < target_dirty_price and lo > abs_min_lo:
            lo = max(abs_min_lo, lo - Decimal("0.50"))
            p_lo, _, _ = price_from_yield_decimal(flows, lo, freq)
        if p_lo < target_dirty_price:
            raise ValueError("Target dirty price exceeds maximum achievable bond price.")

        p_hi, _, _ = price_from_yield_decimal(flows, hi, freq)
        while p_hi > target_dirty_price and hi < Decimal("20"):
            hi *= Decimal("2")
            p_hi, _, _ = price_from_yield_decimal(flows, hi, freq)

        ln_target = target_dirty_price.ln()
        y = max(lo + Decimal("0.001"), min(hi - Decimal("0.001"), initial_guess))
        for _ in range(max_iter):
            p, dp, _ = price_from_yield_decimal(flows, y, freq)
            diff_p = p - target_dirty_price
            if abs(diff_p) <= tol:
                return y
            if diff_p > Decimal("0"):
                lo = max(lo, y)
            else:
                hi = min(hi, y)

            # Solve in log-price space: g(y) = ln(P(y)) - ln(P*), g'(y) = P'(y)/P(y)
            if p > Decimal("0") and dp != Decimal("0"):
                g = p.ln() - ln_target
                dg = dp / p
                y_new = y - g / dg
            else:
                y_new = (lo + hi) / Decimal("2")

            if not (lo < y_new < hi):
                y = (lo + hi) / Decimal("2")
            else:
                y = y_new
            if abs(hi - lo) <= tol:
                return (lo + hi) / Decimal("2")

        return (lo + hi) / Decimal("2")


def price_from_curve_decimal(
    term: BondTermSheet,
    settlement_date: date,
    schedule: tuple[CashFlowEvent, ...],
    curve: YieldCurve,
    spread_bps: Decimal = Decimal("0"),
) -> Decimal:
    """Discount future cash flows on a continuous YieldCurve plus flat spread."""
    flows = build_discounted_flows(term, settlement_date, schedule)
    if not flows:
        return Decimal("0")

    spread_dec = spread_bps / Decimal("10000")
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        pv = Decimal("0")
        for fl in flows:
            t_float = float(fl.year_time)
            df_curve = Decimal(str(curve.discount_factor(t_float)))
            if spread_dec != Decimal("0"):
                df = df_curve * ((-spread_dec * fl.year_time).exp())
            else:
                df = df_curve
            pv += fl.cash_flow_per_100 * df
        return pv


def solve_z_spread_decimal(
    term: BondTermSheet,
    settlement_date: date,
    schedule: tuple[CashFlowEvent, ...],
    curve: YieldCurve,
    target_dirty_price: Decimal,
    tol: Decimal = Decimal("1e-10"),
) -> Decimal:
    """Solve exact zero-volatility spread (in bps) over `curve` matching `target_dirty_price`."""
    flows = build_discounted_flows(term, settlement_date, schedule)
    if not flows:
        return Decimal("0")

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        lo = Decimal("-0.50")
        hi = Decimal("1.00")
        dfs = [Decimal(str(curve.discount_factor(float(fl.year_time)))) for fl in flows]

        def _pv_and_deriv(s: Decimal) -> tuple[Decimal, Decimal]:
            pv = Decimal("0")
            dp_ds = Decimal("0")
            for fl, df0 in zip(flows, dfs):
                df = df0 * ((-s * fl.year_time).exp())
                pv_i = fl.cash_flow_per_100 * df
                pv += pv_i
                dp_ds -= pv_i * fl.year_time
            return pv, dp_ds

        s = Decimal("0.01")
        for _ in range(60):
            pv, deriv = _pv_and_deriv(s)
            diff = pv - target_dirty_price
            if abs(diff) <= tol:
                return s * Decimal("10000")
            if diff > Decimal("0"):
                lo = max(lo, s)
            else:
                hi = min(hi, s)
            s_new = s - diff / deriv if deriv != Decimal("0") else (lo + hi) / Decimal("2")
            s = s_new if (lo < s_new < hi) else (lo + hi) / Decimal("2")
            if abs(hi - lo) <= Decimal("1e-12"):
                break
        return ((lo + hi) / Decimal("2")) * Decimal("10000")


def _option_yields(
    term: BondTermSheet,
    settlement_date: date,
    schedule: tuple[CashFlowEvent, ...],
    dirty_price: Decimal,
    freq: int,
    options: tuple[OptionExercise, ...],
) -> Decimal | None:
    """Compute minimum (for CALL) or maximum/worst yield across future exercise dates."""
    future_opts = [opt for opt in options if opt.exercise_date > settlement_date]
    if not future_opts:
        return None
    yields: list[Decimal] = []
    for opt in future_opts:
        opt_flows = build_discounted_flows(
            term,
            settlement_date,
            schedule,
            cutoff_date=opt.exercise_date,
            strike_override=opt.strike_price,
        )
        if opt_flows:
            yields.append(solve_ytm_decimal(opt_flows, dirty_price, freq))
    if not yields:
        return None
    return min(yields)


def evaluate_bond_exact(
    term: BondTermSheet,
    settlement_date: date,
    market: MarketSnapshot | None = None,
    ytm_override: Decimal | None = None,
    clean_price_override: Decimal | None = None,
) -> BondValuationResult:
    """Run full audit-grade Decimal pricing, yields, spreads, and risk metrics."""
    fwd_curve = market.index_curve if market is not None else None
    schedule = generate_cash_flows(term, valuation_date=settlement_date, forward_curve=fwd_curve)
    accrued_full = compute_accrued_interest(term, settlement_date, schedule)
    scale = Decimal("100") / term.face_value
    accrued_100 = accrued_full * scale

    flows = build_discounted_flows(term, settlement_date, schedule)
    freq = _compounding_frequency(term)

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        if clean_price_override is not None:
            clean_100 = clean_price_override
            dirty_100 = clean_100 + accrued_100
            ytm = solve_ytm_decimal(flows, dirty_100, freq)
        elif ytm_override is not None:
            ytm = ytm_override
            dirty_100, _, _ = price_from_yield_decimal(flows, ytm, freq)
            clean_100 = dirty_100 - accrued_100
        elif market is not None:
            spread_bps = Decimal(str(market.credit_spreads_bps.get(term.rating.upper(), 390.0)))
            dirty_100 = price_from_curve_decimal(
                term, settlement_date, schedule, market.benchmark_curve, spread_bps=spread_bps
            )
            clean_100 = dirty_100 - accrued_100
            ytm = solve_ytm_decimal(flows, dirty_100, freq)
        else:
            ytm = term.coupon_rate
            dirty_100, _, _ = price_from_yield_decimal(flows, ytm, freq)
            clean_100 = dirty_100 - accrued_100

        _, dp_dy, d2p_dy2 = price_from_yield_decimal(flows, ytm, freq)

        # Exact Macaulay & Modified Duration and Convexity
        f_dec = Decimal(freq)
        base = Decimal("1") + ytm / f_dec
        mac_num = Decimal("0")
        for fl in flows:
            df = base ** (-fl.period_exponent)
            mac_num += fl.year_time * fl.cash_flow_per_100 * df

        mac_dur = mac_num / dirty_100 if dirty_100 > 0 else Decimal("0")
        mod_dur = -dp_dy / dirty_100 if dirty_100 > 0 else Decimal("0")
        convexity = d2p_dy2 / dirty_100 if dirty_100 > 0 else Decimal("0")
        dv01 = (-dp_dy) * Decimal("0.0001")

        ytc = _option_yields(term, settlement_date, schedule, dirty_100, freq, term.call_schedule)
        ytp = _option_yields(term, settlement_date, schedule, dirty_100, freq, term.put_schedule)
        ytw = min(ytm, ytc) if ytc is not None else ytm

        eff_dur: Decimal | None = None
        z_spread: Decimal | None = None
        g_spread: Decimal | None = None
        if market is not None:
            spread_bps = Decimal(str(market.credit_spreads_bps.get(term.rating.upper(), 390.0)))
            up_curve = market.benchmark_curve.shifted(parallel_bps=1.0)
            dn_curve = market.benchmark_curve.shifted(parallel_bps=-1.0)
            p_up = price_from_curve_decimal(
                term, settlement_date, schedule, up_curve, spread_bps=spread_bps
            )
            p_dn = price_from_curve_decimal(
                term, settlement_date, schedule, dn_curve, spread_bps=spread_bps
            )
            if dirty_100 > 0:
                eff_dur = (p_dn - p_up) / (Decimal("2") * dirty_100 * Decimal("0.0001"))

            z_spread = solve_z_spread_decimal(
                term, settlement_date, schedule, market.benchmark_curve, dirty_100
            )
            bench_t = max(0.05, float(mac_dur))
            bench_r = Decimal(str(market.benchmark_curve.zero_rate(bench_t)))
            g_spread = (ytm - bench_r) * Decimal("10000")

        market_value = dirty_100 * term.face_value / Decimal("100")

    return BondValuationResult(
        bond_id=term.bond_id,
        settlement_date=settlement_date,
        dirty_price=dirty_100.quantize(QUANT_10, rounding=ROUND_HALF_EVEN),
        clean_price=clean_100.quantize(QUANT_10, rounding=ROUND_HALF_EVEN),
        accrued_interest=accrued_100.quantize(QUANT_10, rounding=ROUND_HALF_EVEN),
        market_value=market_value.quantize(QUANT_8, rounding=ROUND_HALF_EVEN),
        ytm=ytm.quantize(QUANT_12, rounding=ROUND_HALF_EVEN),
        ytc=ytc.quantize(QUANT_12, rounding=ROUND_HALF_EVEN) if ytc is not None else None,
        ytp=ytp.quantize(QUANT_12, rounding=ROUND_HALF_EVEN) if ytp is not None else None,
        ytw=ytw.quantize(QUANT_12, rounding=ROUND_HALF_EVEN),
        macaulay_duration=mac_dur.quantize(QUANT_8, rounding=ROUND_HALF_EVEN),
        modified_duration=mod_dur.quantize(QUANT_8, rounding=ROUND_HALF_EVEN),
        effective_duration=(
            eff_dur.quantize(QUANT_8, rounding=ROUND_HALF_EVEN) if eff_dur is not None else None
        ),
        convexity=convexity.quantize(QUANT_8, rounding=ROUND_HALF_EVEN),
        dv01=dv01.quantize(QUANT_10, rounding=ROUND_HALF_EVEN),
        z_spread_bps=z_spread.quantize(QUANT_8, rounding=ROUND_HALF_EVEN) if z_spread is not None else None,
        g_spread_bps=g_spread.quantize(QUANT_8, rounding=ROUND_HALF_EVEN) if g_spread is not None else None,
    )
