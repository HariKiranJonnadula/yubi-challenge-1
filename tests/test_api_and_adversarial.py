"""Adversarial edge-case tests and FastAPI integration checks."""

from datetime import date, timedelta
from decimal import Decimal

from fastapi.testclient import TestClient
import pytest

from src.api import app
from src.conventions import DayCountConvention, Frequency
from src.pricer_exact import evaluate_bond_exact
from src.term_sheet import BondTermSheet


def test_adversarial_extreme_maturities_and_negative_yield() -> None:
    """Engine remains stable for 1-day maturity, 100-year zero-coupon, and negative yields."""
    settle = date(2026, 6, 15)

    one_day = BondTermSheet(
        bond_id="EDGE-1D",
        issue_date=date(2026, 1, 15),
        maturity_date=settle + timedelta(days=1),
        coupon_rate=Decimal("0.07"),
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_365F,
    )
    res_1d = evaluate_bond_exact(one_day, settle, ytm_override=Decimal("0.065"))
    assert res_1d.dirty_price > Decimal("100")
    assert res_1d.modified_duration > Decimal("0")

    century_zero = BondTermSheet(
        bond_id="EDGE-100Y-ZERO",
        issue_date=settle,
        maturity_date=date(2126, 6, 15),
        coupon_rate=Decimal("0"),
        frequency=Frequency.ZERO,
        day_count=DayCountConvention.ACT_365F,
    )
    res_100y = evaluate_bond_exact(century_zero, settle, ytm_override=Decimal("-0.01"))
    # At -1% yield, 100-year zero trades above par!
    assert res_100y.clean_price > Decimal("200")
    round_trip = evaluate_bond_exact(century_zero, settle, clean_price_override=res_100y.clean_price)
    assert abs(round_trip.ytm - Decimal("-0.01")) < Decimal("1e-9")


def test_malformed_term_sheet_rejected() -> None:
    """Invalid maturity dates or inverted floor/cap raise validation errors."""
    with pytest.raises(ValueError):
        BondTermSheet(
            bond_id="BAD-MAT",
            issue_date=date(2026, 6, 15),
            maturity_date=date(2026, 6, 15),
            coupon_rate=Decimal("0.08"),
        )
    with pytest.raises(ValueError):
        BondTermSheet(
            bond_id="BAD-COLLAR",
            issue_date=date(2026, 6, 15),
            maturity_date=date(2029, 6, 15),
            coupon_rate=Decimal("0.08"),
            is_floating=True,
            floor_rate=Decimal("0.10"),
            cap_rate=Decimal("0.08"),
        )


def test_fastapi_endpoints_and_ui_smoke() -> None:
    """Verify REST endpoints and interactive UI HTML render cleanly."""
    client = TestClient(app)
    assert client.get("/health").status_code == 200
    ui = client.get("/")
    assert ui.status_code == 200
    assert "Yubi Bond Pricer" in ui.text

    term_payload = {
        "bond_id": "API-TEST-1",
        "issue_date": "2026-06-15",
        "maturity_date": "2031-06-15",
        "coupon_rate": "0.08",
        "frequency": 2,
        "day_count": "ACT/365F",
        "rating": "AA+",
    }
    p_resp = client.post(
        "/v1/price",
        json={"term_sheet": term_payload, "settlement_date": "2026-06-15"},
    )
    assert p_resp.status_code == 200
    p_data = p_resp.json()
    assert Decimal(p_data["dirty_price"]) > Decimal("0")
    assert len(p_data["cash_flows"]) == 10

    b_resp = client.post(
        "/v1/price/batch",
        json={"term_sheets": [term_payload, term_payload], "settlement_date": "2026-06-15"},
    )
    assert b_resp.status_code == 200
    assert b_resp.json()["count"] == 2

    c_resp = client.post(
        "/v1/elasticity/clear",
        json={
            "term_sheet": term_payload,
            "settlement_date": "2026-06-15",
            "supply_notional": 400_000_000.0,
        },
    )
    assert c_resp.status_code == 200
    assert c_resp.json()["point_price_elasticity"] < 0.0

    s_resp = client.post(
        "/v1/stress-test",
        json={"term_sheets": [term_payload], "settlement_date": "2026-06-15", "parallel_bps": 100.0},
    )
    assert s_resp.status_code == 200
    assert s_resp.json()["pnl_delta"] < 0.0
