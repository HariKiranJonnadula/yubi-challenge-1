"""Deterministic seeded generator for out-of-sample bond portfolios and market scenarios."""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal
import random

from src.conventions import (
    BusinessDayConvention,
    DayCountConvention,
    Frequency,
    StubType,
)
from src.elasticity import DemandSegment
from src.market_data import DEFAULT_RATING_SPREADS_BPS, MarketSnapshot, YieldCurve
from src.term_sheet import (
    AmortizationEntry,
    BondTermSheet,
    OptionExercise,
    StepCoupon,
)


def build_default_market(valuation_date: date = date(2026, 6, 15)) -> MarketSnapshot:
    """Create a realistic Indian G-Sec / Corporate benchmark market snapshot."""
    tenors = [0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0]
    bench_rates = [0.0645, 0.0655, 0.0670, 0.0685, 0.0695, 0.0710, 0.0722, 0.0735, 0.0748, 0.0754, 0.0758]
    index_rates = [r - 0.0015 for r in bench_rates]
    return MarketSnapshot(
        valuation_date=valuation_date,
        benchmark_curve=YieldCurve(tenors, bench_rates, name="INDIA_GSEC_BENCH"),
        credit_spreads_bps=dict(DEFAULT_RATING_SPREADS_BPS),
        index_curve=YieldCurve(tenors, index_rates, name="MIBOR_OIS_FWD"),
    )


def generate_sample_portfolio(
    n_bonds: int = 100,
    seed: int = 42,
    valuation_date: date = date(2026, 6, 15),
) -> list[BondTermSheet]:
    """Generate `n_bonds` heterogeneous fixed-income securities without hardcoded lookup tables."""
    rng = random.Random(seed)
    dccs = [
        DayCountConvention.ACT_365F,
        DayCountConvention.ACT_ACT_ICMA,
        DayCountConvention.ACT_ACT_ISDA,
        DayCountConvention.THIRTY_360_US,
        DayCountConvention.THIRTY_E_360,
        DayCountConvention.ACT_360,
    ]
    freqs = [
        Frequency.ANNUAL,
        Frequency.SEMI_ANNUAL,
        Frequency.QUARTERLY,
        Frequency.MONTHLY,
        Frequency.ZERO,
    ]
    ratings = list(DEFAULT_RATING_SPREADS_BPS.keys())
    stubs = [
        StubType.SHORT_FRONT,
        StubType.LONG_FRONT,
        StubType.SHORT_BACK,
        StubType.LONG_BACK,
    ]

    portfolio: list[BondTermSheet] = []
    for idx in range(n_bonds):
        issue_offset = rng.randint(30, 1400)
        issue_dt = valuation_date - timedelta(days=issue_offset)
        tenor_days = rng.randint(180, 365 * 20)
        mat_dt = valuation_date + timedelta(days=tenor_days)

        freq = freqs[idx % len(freqs)] if idx < 15 else rng.choice(freqs)
        dcc = dccs[idx % len(dccs)] if idx < 15 else rng.choice(dccs)
        rating = ratings[idx % len(ratings)]
        coupon_bp = rng.randint(550, 1150)
        coupon = Decimal(coupon_bp) / Decimal("10000")
        face = Decimal(str(rng.choice([100, 1000, 100000, 1000000])))

        is_float = idx % 9 == 4 and freq != Frequency.ZERO
        is_step = idx % 11 == 3 and freq != Frequency.ZERO and not is_float and tenor_days > 900
        is_amort = idx % 13 == 5 and tenor_days > 1100
        is_callable = idx % 7 == 2 and tenor_days > 900

        steps: tuple[StepCoupon, ...] = ()
        if is_step:
            mid1 = issue_dt + timedelta(days=(mat_dt - issue_dt).days // 3)
            mid2 = issue_dt + timedelta(days=(2 * (mat_dt - issue_dt).days) // 3)
            steps = (
                StepCoupon(effective_date=mid1, rate=coupon + Decimal("0.0050")),
                StepCoupon(effective_date=mid2, rate=coupon + Decimal("0.0100")),
            )

        amort: tuple[AmortizationEntry, ...] = ()
        if is_amort:
            d1 = valuation_date + timedelta(days=tenor_days // 3)
            d2 = valuation_date + timedelta(days=(2 * tenor_days) // 3)
            amort = (
                AmortizationEntry(payment_date=d1, principal_fraction=Decimal("0.25")),
                AmortizationEntry(payment_date=d2, principal_fraction=Decimal("0.25")),
            )

        calls: tuple[OptionExercise, ...] = ()
        if is_callable:
            c1 = valuation_date + timedelta(days=max(180, tenor_days // 2))
            calls = (
                OptionExercise(exercise_date=c1, strike_price=Decimal("101.00"), option_type="CALL"),
            )

        portfolio.append(
            BondTermSheet(
                bond_id=f"YUBI-{rating}-{idx + 1:05d}",
                currency="INR",
                face_value=face,
                issue_date=issue_dt,
                maturity_date=mat_dt,
                coupon_rate=Decimal("0") if freq == Frequency.ZERO else coupon,
                frequency=freq,
                day_count=dcc,
                business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
                calendar_name="INDIA_FIMMDA",
                stub_type=rng.choice(stubs),
                is_floating=is_float,
                spread_bps=Decimal(str(rng.randint(80, 260))) if is_float else Decimal("0"),
                cap_rate=Decimal("0.1150") if is_float else None,
                floor_rate=Decimal("0.0550") if is_float else None,
                step_coupons=steps,
                amortization_schedule=amort,
                call_schedule=calls,
                rating=rating,
            )
        )

    return portfolio


def default_institutional_demand_segments(
    fair_yield: float = 0.0785,
) -> list[DemandSegment]:
    """Return realistic multi-cohort institutional demand segments for primary issuance."""
    return [
        DemandSegment(
            segment_name="Banks_Treasury",
            model_type="LOGISTIC_YIELD",
            max_demand_notional=450_000_000.0,
            fair_yield=fair_yield - 0.0010,
            yield_sensitivity=620.0,
        ),
        DemandSegment(
            segment_name="Mutual_Funds",
            model_type="LOGISTIC_YIELD",
            max_demand_notional=350_000_000.0,
            fair_yield=fair_yield + 0.0005,
            yield_sensitivity=520.0,
        ),
        DemandSegment(
            segment_name="Insurance_Pension",
            model_type="LOGISTIC_YIELD",
            max_demand_notional=300_000_000.0,
            fair_yield=fair_yield + 0.0015,
            yield_sensitivity=380.0,
        ),
        DemandSegment(
            segment_name="HNI_Wealth",
            model_type="ISOELASTIC_PRICE",
            max_demand_notional=150_000_000.0,
            ref_price=100.0,
            ref_demand_notional=75_000_000.0,
            price_elasticity=4.2,
        ),
    ]
