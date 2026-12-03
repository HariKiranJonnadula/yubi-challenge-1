"""Tests for complex bond schedules, stubs, amortization, FRNs, and accrued interest."""

from datetime import date
from decimal import Decimal

from src.conventions import DayCountConvention, Frequency, StubType
from src.data_gen import build_default_market
from src.schedule import compute_accrued_interest, generate_cash_flows
from src.term_sheet import AmortizationEntry, BondTermSheet, StepCoupon


def test_amortizing_bond_principal_conservation() -> None:
    """Sum of scheduled principal repayments must conserve 100% of face value."""
    term = BondTermSheet(
        bond_id="AMORT-1",
        face_value=Decimal("1000000"),
        issue_date=date(2026, 1, 15),
        maturity_date=date(2030, 1, 15),
        coupon_rate=Decimal("0.08"),
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_365F,
        amortization_schedule=(
            AmortizationEntry(payment_date=date(2027, 7, 15), principal_fraction=Decimal("0.20")),
            AmortizationEntry(payment_date=date(2028, 7, 15), principal_fraction=Decimal("0.30")),
            AmortizationEntry(payment_date=date(2029, 7, 15), principal_fraction=Decimal("0.25")),
        ),
    )
    sched = generate_cash_flows(term)
    total_principal = sum(cf.principal_amount for cf in sched)
    assert total_principal == term.face_value
    # Coupons must strictly decrease as notional amortizes
    assert sched[-1].coupon_amount < sched[0].coupon_amount


def test_step_up_coupon_schedule_monotonic_rates() -> None:
    """Step-up coupons activate on effective_date without affecting prior periods."""
    term = BondTermSheet(
        bond_id="STEP-1",
        issue_date=date(2026, 1, 1),
        maturity_date=date(2029, 1, 1),
        coupon_rate=Decimal("0.07"),
        frequency=Frequency.ANNUAL,
        day_count=DayCountConvention.THIRTY_360_US,
        step_coupons=(
            StepCoupon(effective_date=date(2027, 1, 1), rate=Decimal("0.08")),
            StepCoupon(effective_date=date(2028, 1, 1), rate=Decimal("0.095")),
        ),
    )
    sched = generate_cash_flows(term)
    assert [cf.annual_coupon_rate for cf in sched] == [
        Decimal("0.07"),
        Decimal("0.08"),
        Decimal("0.095"),
    ]


def test_short_vs_long_front_stub() -> None:
    """Long front stub merges initial irregular period with first regular period."""
    base_kwargs = dict(
        bond_id="STUB-1",
        issue_date=date(2026, 3, 15),
        maturity_date=date(2028, 1, 15),
        coupon_rate=Decimal("0.08"),
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
    )
    short_sched = generate_cash_flows(BondTermSheet(stub_type=StubType.SHORT_FRONT, **base_kwargs))
    long_sched = generate_cash_flows(BondTermSheet(stub_type=StubType.LONG_FRONT, **base_kwargs))
    assert len(short_sched) == 4
    assert len(long_sched) == 3
    assert short_sched[0].accrual_end == date(2026, 7, 15)
    assert long_sched[0].accrual_end == date(2027, 1, 15)


def test_frn_cap_and_floor_enforcement() -> None:
    """Floating-rate coupons never breach floor or cap bounds under curve shocks."""
    mkt = build_default_market(date(2026, 6, 15))
    term = BondTermSheet(
        bond_id="FRN-COLLAR",
        issue_date=date(2026, 6, 15),
        maturity_date=date(2029, 6, 15),
        coupon_rate=Decimal("0.065"),
        frequency=Frequency.QUARTERLY,
        day_count=DayCountConvention.ACT_360,
        is_floating=True,
        spread_bps=Decimal("150"),
        floor_rate=Decimal("0.060"),
        cap_rate=Decimal("0.090"),
    )
    high_fwd = mkt.benchmark_curve.shifted(parallel_bps=600.0)
    low_fwd = mkt.benchmark_curve.shifted(parallel_bps=-600.0)
    sched_hi = generate_cash_flows(term, valuation_date=date(2026, 6, 15), forward_curve=high_fwd)
    sched_lo = generate_cash_flows(term, valuation_date=date(2026, 6, 15), forward_curve=low_fwd)
    assert all(cf.annual_coupon_rate <= Decimal("0.090") for cf in sched_hi)
    assert all(cf.annual_coupon_rate >= Decimal("0.060") for cf in sched_lo)


def test_ex_dividend_negative_accrued() -> None:
    """Settlement inside ex-dividend window yields negative accrued interest."""
    term = BondTermSheet(
        bond_id="EXDIV-1",
        issue_date=date(2026, 1, 15),
        maturity_date=date(2028, 1, 15),
        coupon_rate=Decimal("0.08"),
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_365F,
        ex_dividend_days=7,
    )
    sched = generate_cash_flows(term)
    # 3 days before 2026-07-15 coupon
    acc = compute_accrued_interest(term, date(2026, 7, 12), sched)
    assert acc < Decimal("0")
    # 20 days before coupon is cum-dividend -> positive accrued
    acc_cum = compute_accrued_interest(term, date(2026, 6, 25), sched)
    assert acc_cum > Decimal("0")
