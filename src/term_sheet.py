"""Validated fixed-income term-sheet domain models."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.conventions import (
    BusinessDayConvention,
    DayCountConvention,
    Frequency,
    StubType,
)


class StepCoupon(BaseModel):
    """Date-indexed step-up or step-down coupon rate entry."""

    model_config = ConfigDict(frozen=True)

    effective_date: date
    rate: Decimal = Field(ge=Decimal("0"), le=Decimal("1"))


class AmortizationEntry(BaseModel):
    """Scheduled principal amortization event as fraction of original face value."""

    model_config = ConfigDict(frozen=True)

    payment_date: date
    principal_fraction: Decimal = Field(gt=Decimal("0"), le=Decimal("1"))


class OptionExercise(BaseModel):
    """Embedded call or put option exercise date and strike price per 100 face."""

    model_config = ConfigDict(frozen=True)

    exercise_date: date
    strike_price: Decimal = Field(gt=Decimal("0"))
    option_type: Literal["CALL", "PUT"]


class BondTermSheet(BaseModel):
    """Complete deterministic specification of a fixed-income security."""

    model_config = ConfigDict(frozen=True)

    bond_id: str = Field(min_length=1, max_length=64)
    currency: str = Field(default="INR", min_length=3, max_length=3)
    face_value: Decimal = Field(default=Decimal("100"), gt=Decimal("0"))
    issue_date: date
    dated_date: date | None = None
    maturity_date: date
    coupon_rate: Decimal = Field(ge=Decimal("0"), le=Decimal("1"))
    frequency: Frequency = Frequency.SEMI_ANNUAL
    day_count: DayCountConvention = DayCountConvention.ACT_365F
    business_day_convention: BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING
    calendar_name: str = "INDIA_FIMMDA"
    end_of_month: bool = True
    stub_type: StubType = StubType.SHORT_FRONT
    first_coupon_date: date | None = None
    penultimate_coupon_date: date | None = None
    redemption_price: Decimal = Field(default=Decimal("100"), gt=Decimal("0"))
    ex_dividend_days: int = Field(default=0, ge=0, le=90)

    # Floating rate note parameters
    is_floating: bool = False
    spread_bps: Decimal = Decimal("0")
    cap_rate: Decimal | None = Field(default=None, ge=Decimal("0"), le=Decimal("1"))
    floor_rate: Decimal | None = Field(default=None, ge=Decimal("0"), le=Decimal("1"))

    # Complex schedules
    step_coupons: tuple[StepCoupon, ...] = ()
    amortization_schedule: tuple[AmortizationEntry, ...] = ()
    call_schedule: tuple[OptionExercise, ...] = ()
    put_schedule: tuple[OptionExercise, ...] = ()

    rating: str = "AAA"

    @property
    def accrual_anchor_date(self) -> date:
        """Return dated_date if provided, otherwise issue_date."""
        return self.dated_date or self.issue_date

    @model_validator(mode="after")
    def _validate_term_sheet(self) -> "BondTermSheet":
        anchor = self.accrual_anchor_date
        if self.maturity_date <= anchor:
            raise ValueError("maturity_date must be strictly after dated_date/issue_date")
        if self.first_coupon_date is not None:
            if not (anchor < self.first_coupon_date <= self.maturity_date):
                raise ValueError("first_coupon_date must lie in (dated_date, maturity_date]")
        if self.penultimate_coupon_date is not None:
            if not (anchor <= self.penultimate_coupon_date < self.maturity_date):
                raise ValueError("penultimate_coupon_date must lie in [dated_date, maturity_date)")
        if (
            self.cap_rate is not None
            and self.floor_rate is not None
            and self.floor_rate > self.cap_rate
        ):
            raise ValueError("floor_rate cannot exceed cap_rate")
        if self.amortization_schedule:
            total_amort = sum(a.principal_fraction for a in self.amortization_schedule)
            if total_amort > Decimal("1.0000000001"):
                raise ValueError("Sum of amortization principal fractions cannot exceed 1.0")
            for entry in self.amortization_schedule:
                if not (anchor < entry.payment_date <= self.maturity_date):
                    raise ValueError("Amortization payment_date must lie in (dated_date, maturity_date]")
        for opt in (*self.call_schedule, *self.put_schedule):
            if not (anchor < opt.exercise_date <= self.maturity_date):
                raise ValueError("Option exercise_date must lie in (dated_date, maturity_date]")
        return self
