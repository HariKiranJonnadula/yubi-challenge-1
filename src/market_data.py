"""Deterministic yield curves, credit spreads, and scenario stress shocks."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Sequence

import numpy as np
from scipy.interpolate import PchipInterpolator


DEFAULT_RATING_SPREADS_BPS: dict[str, float] = {
    "SOV": 0.0,
    "AAA": 35.0,
    "AA+": 60.0,
    "AA": 85.0,
    "AA-": 115.0,
    "A+": 150.0,
    "A": 195.0,
    "A-": 245.0,
    "BBB+": 310.0,
    "BBB": 390.0,
    "BBB-": 480.0,
    "BB": 680.0,
}


class YieldCurve:
    """Monotone PCHIP log-discount-factor yield curve with flat forward extrapolation."""

    def __init__(
        self,
        tenors_years: Sequence[float],
        zero_rates: Sequence[float],
        name: str = "GSEC_INR",
    ) -> None:
        if len(tenors_years) != len(zero_rates) or len(tenors_years) < 2:
            raise ValueError("tenors_years and zero_rates must have matching length >= 2")
        t_arr = np.asarray(tenors_years, dtype=np.float64)
        r_arr = np.asarray(zero_rates, dtype=np.float64)
        if np.any(np.diff(t_arr) <= 0) or np.any(t_arr <= 0):
            raise ValueError("tenors_years must be strictly positive and strictly increasing")

        self.name = name
        self.tenors = t_arr
        self.zero_rates = r_arr

        # Anchor t=0 -> ln(DF)=0 so short end interpolates smoothly and preserves DF(0)=1
        t_ext = np.concatenate(([0.0], t_arr))
        ln_df_ext = np.concatenate(([0.0], -r_arr * t_arr))
        self._pchip = PchipInterpolator(t_ext, ln_df_ext, extrapolate=False)
        self._max_t = float(t_arr[-1])
        self._max_ln_df = float(ln_df_ext[-1])
        # Terminal instantaneous forward rate from final PCHIP derivative
        self._terminal_fwd = float(-self._pchip.derivative()(self._max_t))

    def log_discount_factor(self, t: np.ndarray | float) -> np.ndarray | float:
        """Evaluate ln(DF(t)) vectorized or scalar."""
        scalar = np.isscalar(t)
        t_arr = np.atleast_1d(np.asarray(t, dtype=np.float64))
        out = np.empty_like(t_arr, dtype=np.float64)

        zero_mask = t_arr <= 0.0
        in_range = (t_arr > 0.0) & (t_arr <= self._max_t)
        tail_mask = t_arr > self._max_t

        out[zero_mask] = 0.0
        if np.any(in_range):
            out[in_range] = self._pchip(t_arr[in_range])
        if np.any(tail_mask):
            out[tail_mask] = self._max_ln_df - self._terminal_fwd * (t_arr[tail_mask] - self._max_t)

        return float(out[0]) if scalar else out

    def discount_factor(self, t: np.ndarray | float) -> np.ndarray | float:
        """Evaluate continuous discount factor DF(t) = exp(ln(DF(t)))."""
        ln_df = self.log_discount_factor(t)
        return float(np.exp(ln_df)) if np.isscalar(t) else np.exp(ln_df)

    def zero_rate(self, t: np.ndarray | float) -> np.ndarray | float:
        """Evaluate continuously compounded zero rate r(t) = -ln(DF(t)) / t."""
        if np.isscalar(t):
            if float(t) <= 0.0:
                return float(self.zero_rates[0])
            return float(-self.log_discount_factor(float(t)) / float(t))
        t_arr = np.asarray(t, dtype=np.float64)
        ln_df = np.asarray(self.log_discount_factor(t_arr), dtype=np.float64)
        out = np.empty_like(t_arr)
        pos = t_arr > 0.0
        out[pos] = -ln_df[pos] / t_arr[pos]
        out[~pos] = self.zero_rates[0]
        return out

    def forward_rate(self, t1: float, t2: float) -> float:
        """Compute continuously compounded forward rate over `[t1, t2]`."""
        if t2 <= t1:
            raise ValueError("t2 must be strictly greater than t1")
        ln_df1 = float(self.log_discount_factor(t1))
        ln_df2 = float(self.log_discount_factor(t2))
        return (ln_df1 - ln_df2) / (t2 - t1)

    def shifted(
        self,
        parallel_bps: float = 0.0,
        twist_bps: float = 0.0,
        pivot_years: float = 5.0,
        butterfly_bps: float = 0.0,
    ) -> "YieldCurve":
        """Return a stressed YieldCurve with deterministic parallel/twist/butterfly shifts."""
        parallel = parallel_bps / 10000.0
        twist = twist_bps / 10000.0
        butterfly = butterfly_bps / 10000.0
        span = max(float(self.tenors[-1] - self.tenors[0]), 1.0)
        rel = (self.tenors - pivot_years) / (span * 0.5)
        # Twist: -twist at short end, +twist at long end; Butterfly: wings up, belly down
        new_rates = self.zero_rates + parallel + twist * np.tanh(rel) + butterfly * (rel**2 - 0.5)
        return YieldCurve(self.tenors, new_rates, name=f"{self.name}_STRESSED")


@dataclass(frozen=True, slots=True)
class MarketSnapshot:
    """Immutable market data snapshot for reproducible valuation."""

    valuation_date: date
    benchmark_curve: YieldCurve
    credit_spreads_bps: dict[str, float]
    index_curve: YieldCurve | None = None

    def credit_curve_for_rating(self, rating: str) -> YieldCurve:
        """Return rating-adjusted curve by adding deterministic credit spread."""
        spread = self.credit_spreads_bps.get(rating.upper(), DEFAULT_RATING_SPREADS_BPS.get("BBB", 390.0))
        return self.benchmark_curve.shifted(parallel_bps=spread)
