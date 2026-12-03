"""Financial day-count conventions, holiday calendars, and business-day rolls."""

from __future__ import annotations

import calendar
from datetime import date, timedelta
from decimal import Decimal
from enum import Enum, IntEnum
from functools import lru_cache
from typing import Iterable


class DayCountConvention(str, Enum):
    """Supported market-standard fixed-income day-count conventions."""

    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACT_ISDA"
    ACT_ACT_ICMA = "ACT/ACT_ICMA"
    THIRTY_360_US = "30/360_US"
    THIRTY_E_360 = "30E/360"
    THIRTY_E_360_ISDA = "30E/360_ISDA"


class BusinessDayConvention(str, Enum):
    """Standard ISDA business-day adjustment rules."""

    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"
    MODIFIED_PRECEDING = "MODIFIED_PRECEDING"


class Frequency(IntEnum):
    """Coupon payment frequency per year."""

    ZERO = 0
    ANNUAL = 1
    SEMI_ANNUAL = 2
    QUARTERLY = 4
    MONTHLY = 12


class StubType(str, Enum):
    """Coupon schedule stub placement and sizing convention."""

    SHORT_FRONT = "SHORT_FRONT"
    LONG_FRONT = "LONG_FRONT"
    SHORT_BACK = "SHORT_BACK"
    LONG_BACK = "LONG_BACK"


def is_end_of_month(d: date) -> bool:
    """Return True if `d` is the last calendar day of its month."""
    return d.day == calendar.monthrange(d.year, d.month)[1]


def add_months(d: date, months: int, preserve_eom: bool = True) -> date:
    """Shift date by `months` (positive or negative), clamping to month end."""
    total_months = (d.year * 12 + (d.month - 1)) + months
    target_year = total_months // 12
    target_month = (total_months % 12) + 1
    last_day = calendar.monthrange(target_year, target_month)[1]
    if preserve_eom and is_end_of_month(d):
        return date(target_year, target_month, last_day)
    return date(target_year, target_month, min(d.day, last_day))


class HolidayCalendar:
    """Deterministic business-day calendar with weekend and holiday lookups."""

    def __init__(self, name: str, holidays: Iterable[date] = ()) -> None:
        self.name = name
        self.holidays: frozenset[date] = frozenset(holidays)

    def is_business_day(self, d: date) -> bool:
        """Return True when `d` is Monday-Friday and not a calendar holiday."""
        return d.weekday() < 5 and d not in self.holidays

    def adjust(self, d: date, convention: BusinessDayConvention) -> date:
        """Adjust `d` according to `convention` without mutating input."""
        if convention == BusinessDayConvention.UNADJUSTED or self.is_business_day(d):
            return d

        if convention in (
            BusinessDayConvention.FOLLOWING,
            BusinessDayConvention.MODIFIED_FOLLOWING,
        ):
            candidate = d
            while not self.is_business_day(candidate):
                candidate += timedelta(days=1)
            if (
                convention == BusinessDayConvention.MODIFIED_FOLLOWING
                and candidate.month != d.month
            ):
                candidate = d
                while not self.is_business_day(candidate):
                    candidate -= timedelta(days=1)
            return candidate

        if convention in (
            BusinessDayConvention.PRECEDING,
            BusinessDayConvention.MODIFIED_PRECEDING,
        ):
            candidate = d
            while not self.is_business_day(candidate):
                candidate -= timedelta(days=1)
            if (
                convention == BusinessDayConvention.MODIFIED_PRECEDING
                and candidate.month != d.month
            ):
                candidate = d
                while not self.is_business_day(candidate):
                    candidate += timedelta(days=1)
            return candidate

        raise ValueError(f"Unsupported business day convention: {convention}")


@lru_cache(maxsize=16)
def get_calendar(name: str, start_year: int = 2000, end_year: int = 2080) -> HolidayCalendar:
    """Build deterministic fixed-date holiday calendar across `[start_year, end_year]`."""
    key = name.upper()
    if key in ("NONE", "WEEKEND_ONLY"):
        return HolidayCalendar(key, ())

    holidays: set[date] = set()
    if key in ("INDIA_FIMMDA", "IN_NSE", "IN"):
        fixed_mm_dd = ((1, 26), (4, 14), (5, 1), (8, 15), (10, 2), (12, 25))
        for yr in range(start_year, end_year + 1):
            for m, day in fixed_mm_dd:
                holidays.add(date(yr, m, day))
        return HolidayCalendar(key, holidays)

    if key in ("TARGET", "EU"):
        fixed_mm_dd = ((1, 1), (5, 1), (12, 25), (12, 26))
        for yr in range(start_year, end_year + 1):
            for m, day in fixed_mm_dd:
                holidays.add(date(yr, m, day))
        return HolidayCalendar(key, holidays)

    if key in ("US_SIFMA", "US"):
        for yr in range(start_year, end_year + 1):
            for m, day in ((1, 1), (6, 19), (7, 4), (11, 11), (12, 25)):
                obs = date(yr, m, day)
                if obs.weekday() == 5:
                    obs -= timedelta(days=1)
                elif obs.weekday() == 6:
                    obs += timedelta(days=1)
                holidays.add(obs)
        return HolidayCalendar(key, holidays)

    raise ValueError(f"Unknown holiday calendar: {name}")


def _act_act_isda(start: date, end: date) -> Decimal:
    """Exact ISDA Actual/Actual split across leap and non-leap calendar years."""
    total = Decimal(0)
    cur = start
    while cur.year < end.year:
        year_end = date(cur.year + 1, 1, 1)
        days_in_seg = (year_end - cur).days
        denom = 366 if calendar.isleap(cur.year) else 365
        total += Decimal(days_in_seg) / Decimal(denom)
        cur = year_end
    days_rem = (end - cur).days
    denom = 366 if calendar.isleap(cur.year) else 365
    total += Decimal(days_rem) / Decimal(denom)
    return total


def _act_act_icma(
    start: date,
    end: date,
    ref_start: date | None,
    ref_end: date | None,
    frequency: int,
) -> Decimal:
    """Exact ICMA Actual/Actual using quasi-coupon reference period."""
    freq = max(frequency, 1)
    r_start = ref_start or start
    r_end = ref_end or end
    ref_days = (r_end - r_start).days
    if ref_days <= 0:
        raise ValueError("Reference period end must exceed reference period start.")
    act_days = (end - start).days
    if start >= r_start and end <= r_end:
        return Decimal(act_days) / (Decimal(freq) * Decimal(ref_days))

    # Long stub period: step forward in notional quasi-coupon intervals
    months_per_period = 12 // freq if 12 % freq == 0 else 6
    total = Decimal(0)
    cur = start
    q_start = r_start
    q_end = r_end
    while cur < end:
        seg_end = min(end, q_end)
        if seg_end > cur:
            q_days = (q_end - q_start).days
            total += Decimal((seg_end - cur).days) / (Decimal(freq) * Decimal(q_days))
            cur = seg_end
        q_start = q_end
        q_end = add_months(q_end, months_per_period, preserve_eom=True)
    return total


def _thirty_360(
    start: date,
    end: date,
    convention: DayCountConvention,
    is_maturity: bool = False,
) -> Decimal:
    """Exact 30/360 family (US Bond Basis, 30E/360, 30E/360 ISDA)."""
    y1, m1, d1 = start.year, start.month, start.day
    y2, m2, d2 = end.year, end.month, end.day

    if convention == DayCountConvention.THIRTY_360_US:
        feb_end_1 = m1 == 2 and d1 == calendar.monthrange(y1, 2)[1]
        feb_end_2 = m2 == 2 and d2 == calendar.monthrange(y2, 2)[1]
        if feb_end_1 and feb_end_2:
            d2 = 30
        if feb_end_1 or d1 == 31:
            d1 = 30
        if d2 == 31 and d1 == 30:
            d2 = 30
    elif convention == DayCountConvention.THIRTY_E_360:
        if d1 == 31:
            d1 = 30
        if d2 == 31:
            d2 = 30
    elif convention == DayCountConvention.THIRTY_E_360_ISDA:
        if d1 == calendar.monthrange(y1, m1)[1]:
            d1 = 30
        if d2 == calendar.monthrange(y2, m2)[1] and not (is_maturity and m2 == 2):
            d2 = 30
    else:
        raise ValueError(f"Not a 30/360 convention: {convention}")

    numerator = 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)
    return Decimal(numerator) / Decimal(360)


def year_fraction(
    start: date,
    end: date,
    convention: DayCountConvention,
    ref_start: date | None = None,
    ref_end: date | None = None,
    frequency: int = 2,
    is_maturity: bool = False,
) -> Decimal:
    """Compute exact year fraction between `start` and `end` as Decimal."""
    if start == end:
        return Decimal(0)
    if end < start:
        return -year_fraction(
            end,
            start,
            convention,
            ref_start=ref_start,
            ref_end=ref_end,
            frequency=frequency,
            is_maturity=is_maturity,
        )

    if convention == DayCountConvention.ACT_360:
        return Decimal((end - start).days) / Decimal(360)
    if convention == DayCountConvention.ACT_365F:
        return Decimal((end - start).days) / Decimal(365)
    if convention == DayCountConvention.ACT_ACT_ISDA:
        return _act_act_isda(start, end)
    if convention == DayCountConvention.ACT_ACT_ICMA:
        return _act_act_icma(start, end, ref_start, ref_end, frequency)
    if convention in (
        DayCountConvention.THIRTY_360_US,
        DayCountConvention.THIRTY_E_360,
        DayCountConvention.THIRTY_E_360_ISDA,
    ):
        return _thirty_360(start, end, convention, is_maturity=is_maturity)

    raise ValueError(f"Unsupported day count convention: {convention}")
