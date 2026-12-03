"""Deterministic cash-flow schedule generation and accrued interest."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Protocol

from src.conventions import (
    BusinessDayConvention,
    DayCountConvention,
    Frequency,
    HolidayCalendar,
    StubType,
    add_months,
    get_calendar,
    is_end_of_month,
    year_fraction,
)
from src.term_sheet import BondTermSheet


class ForwardRateProvider(Protocol):
    """Protocol for projecting floating-rate coupons from a forward curve."""

    def forward_rate(self, t1: float, t2: float) -> float: ...


@dataclass(frozen=True, slots=True)
class CashFlowEvent:
    """Single deterministic bond cash-flow period."""

    period_index: int
    accrual_start: date
    accrual_end: date
    payment_date: date
    ref_start: date
    ref_end: date
    day_count_fraction: Decimal
    notional_outstanding: Decimal
    annual_coupon_rate: Decimal
    coupon_amount: Decimal
    principal_amount: Decimal
    total_cash_flow: Decimal
    is_maturity: bool


def _generate_unadjusted_dates(term: BondTermSheet) -> list[date]:
    """Build strictly increasing unadjusted accrual boundary dates."""
    anchor = term.accrual_anchor_date
    maturity = term.maturity_date
    if term.frequency == Frequency.ZERO:
        return [anchor, maturity]

    months = 12 // int(term.frequency)
    eom = term.end_of_month and is_end_of_month(
        maturity if term.stub_type in (StubType.SHORT_FRONT, StubType.LONG_FRONT) else anchor
    )

    if term.stub_type in (StubType.SHORT_FRONT, StubType.LONG_FRONT):
        dates: list[date] = [maturity]
        cur = term.penultimate_coupon_date or add_months(maturity, -months, preserve_eom=eom)
        step = 1
        base = term.penultimate_coupon_date or maturity
        if term.penultimate_coupon_date is not None:
            dates.append(term.penultimate_coupon_date)
            cur = add_months(term.penultimate_coupon_date, -months, preserve_eom=eom)
            base = term.penultimate_coupon_date
        while cur > anchor:
            if term.first_coupon_date is not None and cur < term.first_coupon_date:
                break
            dates.append(cur)
            step += 1
            cur = add_months(base, -step * months, preserve_eom=eom)
        if term.first_coupon_date is not None and term.first_coupon_date not in dates:
            if anchor < term.first_coupon_date < dates[-1]:
                dates.append(term.first_coupon_date)
        dates.append(anchor)
        dates.reverse()
        if (
            term.stub_type == StubType.LONG_FRONT
            and len(dates) >= 3
            and (dates[1] - dates[0]).days < (dates[2] - dates[1]).days - 3
        ):
            dates.pop(1)
        return dates

    # Backward/forward generation for SHORT_BACK / LONG_BACK
    dates = [anchor]
    if term.first_coupon_date is not None:
        dates.append(term.first_coupon_date)
        base = term.first_coupon_date
    else:
        base = anchor
    step = 1
    cur = add_months(base, months, preserve_eom=eom)
    while cur < maturity:
        if term.penultimate_coupon_date is not None and cur > term.penultimate_coupon_date:
            break
        dates.append(cur)
        step += 1
        cur = add_months(base, step * months, preserve_eom=eom)
    if term.penultimate_coupon_date is not None and term.penultimate_coupon_date not in dates:
        if dates[-1] < term.penultimate_coupon_date < maturity:
            dates.append(term.penultimate_coupon_date)
    dates.append(maturity)
    if (
        term.stub_type == StubType.LONG_BACK
        and len(dates) >= 3
        and (dates[-1] - dates[-2]).days < (dates[-2] - dates[-3]).days - 3
    ):
        dates.pop(-2)
    return dates


def _effective_coupon_rate(
    term: BondTermSheet,
    period_start: date,
    period_end: date,
    valuation_date: date | None,
    forward_curve: ForwardRateProvider | None,
) -> Decimal:
    """Resolve fixed, step-up, or floating-rate annual coupon for a period."""
    if term.is_floating:
        spread = term.spread_bps / Decimal("10000")
        if forward_curve is not None and valuation_date is not None and period_end > valuation_date:
            t1 = max(0.0, (period_start - valuation_date).days / 365.0)
            t2 = max(t1 + 1e-6, (period_end - valuation_date).days / 365.0)
            fwd = Decimal(str(round(forward_curve.forward_rate(t1, t2), 10)))
            rate = fwd + spread
        else:
            rate = term.coupon_rate + spread
        if term.floor_rate is not None:
            rate = max(rate, term.floor_rate)
        if term.cap_rate is not None:
            rate = min(rate, term.cap_rate)
        return max(Decimal("0"), rate)

    rate = term.coupon_rate
    if term.step_coupons:
        for step in sorted(term.step_coupons, key=lambda s: s.effective_date):
            if step.effective_date <= period_start:
                rate = step.rate
    return rate


def generate_cash_flows(
    term: BondTermSheet,
    valuation_date: date | None = None,
    forward_curve: ForwardRateProvider | None = None,
    calendar: HolidayCalendar | None = None,
) -> tuple[CashFlowEvent, ...]:
    """Generate the complete deterministic cash-flow schedule for `term`."""
    cal = calendar or get_calendar(term.calendar_name)
    dates = _generate_unadjusted_dates(term)
    freq = max(int(term.frequency), 1)
    months = 12 // freq if 12 % freq == 0 else 6

    amort_map = sorted(term.amortization_schedule, key=lambda a: a.payment_date)
    amort_idx = 0
    remaining_fraction = Decimal("1")
    redemption_factor = term.redemption_price / Decimal("100")

    events: list[CashFlowEvent] = []
    num_periods = len(dates) - 1

    for idx in range(num_periods):
        u_start = dates[idx]
        u_end = dates[idx + 1]
        is_mat = idx == num_periods - 1
        pay_date = cal.adjust(u_end, term.business_day_convention)

        # Quasi-coupon reference period for ACT/ACT ICMA
        if idx == 0:
            ref_end = u_end
            ref_start = add_months(ref_end, -months, preserve_eom=term.end_of_month)
        elif is_mat:
            ref_start = u_start
            ref_end = add_months(ref_start, months, preserve_eom=term.end_of_month)
        else:
            ref_start = u_start
            ref_end = u_end

        if term.frequency == Frequency.ZERO:
            dcf = Decimal("0")
            rate = Decimal("0")
            coupon_amt = Decimal("0")
        else:
            dcf = year_fraction(
                u_start,
                u_end,
                term.day_count,
                ref_start=ref_start,
                ref_end=ref_end,
                frequency=freq,
                is_maturity=is_mat,
            )
            rate = _effective_coupon_rate(term, u_start, u_end, valuation_date, forward_curve)
            notional = term.face_value * remaining_fraction
            coupon_amt = notional * rate * dcf

        notional_for_period = term.face_value * remaining_fraction

        principal_frac = Decimal("0")
        while amort_idx < len(amort_map) and amort_map[amort_idx].payment_date <= u_end:
            principal_frac += amort_map[amort_idx].principal_fraction
            amort_idx += 1

        if is_mat:
            # Conserve 100% of remaining principal at final redemption
            principal_frac = remaining_fraction
            principal_amt = term.face_value * principal_frac * redemption_factor
        else:
            principal_frac = min(principal_frac, remaining_fraction)
            principal_amt = term.face_value * principal_frac

        remaining_fraction -= principal_frac
        events.append(
            CashFlowEvent(
                period_index=idx + 1,
                accrual_start=u_start,
                accrual_end=u_end,
                payment_date=pay_date,
                ref_start=ref_start,
                ref_end=ref_end,
                day_count_fraction=dcf,
                notional_outstanding=notional_for_period,
                annual_coupon_rate=rate,
                coupon_amount=coupon_amt,
                principal_amount=principal_amt,
                total_cash_flow=coupon_amt + principal_amt,
                is_maturity=is_mat,
            )
        )

    return tuple(events)


def compute_accrued_interest(
    term: BondTermSheet,
    settlement_date: date,
    schedule: tuple[CashFlowEvent, ...],
) -> Decimal:
    """Compute exact accrued interest as of `settlement_date`."""
    if term.frequency == Frequency.ZERO or settlement_date <= term.accrual_anchor_date:
        return Decimal("0")
    if settlement_date >= term.maturity_date:
        return Decimal("0")

    freq = max(int(term.frequency), 1)
    for cf in schedule:
        if cf.accrual_start <= settlement_date < cf.accrual_end:
            if term.ex_dividend_days > 0:
                days_to_coupon = (cf.accrual_end - settlement_date).days
                if days_to_coupon <= term.ex_dividend_days:
                    ex_dcf = year_fraction(
                        settlement_date,
                        cf.accrual_end,
                        term.day_count,
                        ref_start=cf.ref_start,
                        ref_end=cf.ref_end,
                        frequency=freq,
                        is_maturity=cf.is_maturity,
                    )
                    return -(cf.notional_outstanding * cf.annual_coupon_rate * ex_dcf)

            accrued_dcf = year_fraction(
                cf.accrual_start,
                settlement_date,
                term.day_count,
                ref_start=cf.ref_start,
                ref_end=cf.ref_end,
                frequency=freq,
                is_maturity=False,
            )
            return cf.notional_outstanding * cf.annual_coupon_rate * accrued_dcf

    return Decimal("0")
