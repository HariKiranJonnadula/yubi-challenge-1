"""Tests for day-count conventions, business-day rolls, and holiday calendars."""

from datetime import date
from decimal import Decimal

import pytest

from src.conventions import (
    BusinessDayConvention,
    DayCountConvention,
    get_calendar,
    year_fraction,
)


def test_day_count_partition_of_unity() -> None:
    """For additive conventions, sum of sub-interval fractions equals full-interval fraction."""
    d0 = date(2024, 1, 15)  # leap year
    d1 = date(2024, 7, 15)
    d2 = date(2025, 3, 20)
    for dcc in (
        DayCountConvention.ACT_360,
        DayCountConvention.ACT_365F,
        DayCountConvention.ACT_ACT_ISDA,
        DayCountConvention.THIRTY_E_360,
    ):
        lhs = year_fraction(d0, d1, dcc) + year_fraction(d1, d2, dcc)
        rhs = year_fraction(d0, d2, dcc)
        assert abs(lhs - rhs) < Decimal("1e-24"), f"Additivity failed for {dcc}"


def test_act_act_isda_leap_year_exact_split() -> None:
    """Span across 2024 leap year and 2025 non-leap year splits by 366 and 365."""
    start = date(2024, 12, 31)
    end = date(2025, 1, 2)
    expected = Decimal(1) / Decimal(366) + Decimal(1) / Decimal(365)
    assert year_fraction(start, end, DayCountConvention.ACT_ACT_ISDA) == expected


def test_act_act_icma_regular_semi_annual_exact_half() -> None:
    """Regular semi-annual ICMA coupon period equals exactly 0.50."""
    s = date(2026, 2, 15)
    e = date(2026, 8, 15)
    assert year_fraction(s, e, DayCountConvention.ACT_ACT_ICMA, s, e, frequency=2) == Decimal("0.5")


def test_thirty_360_february_eom_and_antisymmetry() -> None:
    """30/360 US and 30E/360 handle Feb EOM and antisymmetry year_fraction(a, b) = -year_fraction(b, a)."""
    a = date(2024, 2, 29)
    b = date(2025, 2, 28)
    yf_us = year_fraction(a, b, DayCountConvention.THIRTY_360_US)
    assert yf_us == Decimal("1")
    for dcc in DayCountConvention:
        assert year_fraction(a, b, dcc) == -year_fraction(b, a, dcc)
        assert year_fraction(a, a, dcc) == Decimal("0")


def test_modified_following_month_boundary_roll() -> None:
    """Modified Following rolls backward if Following crosses into next month."""
    cal = get_calendar("INDIA_FIMMDA")
    # 2026-10-31 is Saturday; Following -> Nov 2, so Modified Following -> Fri 2026-10-30
    sat_eom = date(2026, 10, 31)
    assert cal.adjust(sat_eom, BusinessDayConvention.FOLLOWING) == date(2026, 11, 2)
    assert cal.adjust(sat_eom, BusinessDayConvention.MODIFIED_FOLLOWING) == date(2026, 10, 30)
    # 2026-08-15 is Saturday AND Independence Day; Modified Following stays in Aug -> Mon 2026-08-17;
    # Preceding rolls back -> Fri 2026-08-14
    assert cal.adjust(date(2026, 8, 15), BusinessDayConvention.MODIFIED_FOLLOWING) == date(2026, 8, 17)
    assert cal.adjust(date(2026, 8, 15), BusinessDayConvention.PRECEDING) == date(2026, 8, 14)


def test_invalid_icma_reference_period_raises() -> None:
    with pytest.raises(ValueError):
        year_fraction(
            date(2026, 1, 1),
            date(2026, 6, 1),
            DayCountConvention.ACT_ACT_ICMA,
            ref_start=date(2026, 6, 1),
            ref_end=date(2026, 1, 1),
        )
