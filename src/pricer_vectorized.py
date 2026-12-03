"""High-throughput vectorized NumPy batch bond pricing and YTM/risk solver."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Sequence

import numpy as np

from src.market_data import MarketSnapshot
from src.pricer_exact import _compounding_frequency, build_discounted_flows
from src.schedule import compute_accrued_interest, generate_cash_flows
from src.term_sheet import BondTermSheet


@dataclass(frozen=True, slots=True)
class PreparedBatch:
    """Contiguous SoA (Structure-of-Arrays) matrix layout for N heterogeneous bonds."""

    bond_ids: tuple[str, ...]
    face_values: np.ndarray       # (N,)
    freqs: np.ndarray             # (N,)
    accrued_100: np.ndarray       # (N,)
    cf_matrix: np.ndarray         # (N, M_max)
    exp_matrix: np.ndarray        # (N, M_max)
    time_matrix: np.ndarray       # (N, M_max)
    valid_mask: np.ndarray        # (N, M_max) bool
    ratings: tuple[str, ...]

    @property
    def size(self) -> int:
        return len(self.bond_ids)


@dataclass(frozen=True, slots=True)
class BatchValuationResult:
    """Vectorized valuation outputs aligned index-for-index with `PreparedBatch`."""

    bond_ids: tuple[str, ...]
    dirty_price: np.ndarray
    clean_price: np.ndarray
    accrued_interest: np.ndarray
    market_value: np.ndarray
    ytm: np.ndarray
    macaulay_duration: np.ndarray
    modified_duration: np.ndarray
    convexity: np.ndarray
    dv01: np.ndarray


def prepare_batch(
    terms: Sequence[BondTermSheet],
    settlement_date: date,
    market: MarketSnapshot | None = None,
) -> PreparedBatch:
    """Compile heterogeneous term sheets into padded contiguous NumPy tensors."""
    n = len(terms)
    if n == 0:
        raise ValueError("Batch must contain at least one bond.")

    fwd_curve = market.index_curve if market is not None else None
    all_flows = []
    accrued_arr = np.zeros(n, dtype=np.float64)
    face_arr = np.zeros(n, dtype=np.float64)
    freq_arr = np.zeros(n, dtype=np.float64)
    max_len = 1

    for i, term in enumerate(terms):
        schedule = generate_cash_flows(term, valuation_date=settlement_date, forward_curve=fwd_curve)
        accrued_full = compute_accrued_interest(term, settlement_date, schedule)
        scale = 100.0 / float(term.face_value)
        accrued_arr[i] = float(accrued_full) * scale
        face_arr[i] = float(term.face_value)
        freq_arr[i] = float(_compounding_frequency(term))

        flows = build_discounted_flows(term, settlement_date, schedule)
        all_flows.append(flows)
        if len(flows) > max_len:
            max_len = len(flows)

    cf_mat = np.zeros((n, max_len), dtype=np.float64)
    exp_mat = np.zeros((n, max_len), dtype=np.float64)
    time_mat = np.zeros((n, max_len), dtype=np.float64)
    mask = np.zeros((n, max_len), dtype=bool)

    for i, flows in enumerate(all_flows):
        m = len(flows)
        if m == 0:
            continue
        cf_mat[i, :m] = [float(fl.cash_flow_per_100) for fl in flows]
        exp_mat[i, :m] = [float(fl.period_exponent) for fl in flows]
        time_mat[i, :m] = [float(fl.year_time) for fl in flows]
        mask[i, :m] = True

    return PreparedBatch(
        bond_ids=tuple(t.bond_id for t in terms),
        face_values=face_arr,
        freqs=freq_arr,
        accrued_100=accrued_arr,
        cf_matrix=cf_mat,
        exp_matrix=exp_mat,
        time_matrix=time_mat,
        valid_mask=mask,
        ratings=tuple(t.rating for t in terms),
    )


def price_batch_from_yields(
    batch: PreparedBatch,
    yields: np.ndarray,
) -> BatchValuationResult:
    """Vectorized pricing and Greeks for N bonds given yield array `yields` (N,)."""
    y = np.asarray(yields, dtype=np.float64)
    if y.shape != (batch.size,):
        raise ValueError(f"Expected yields shape ({batch.size},), got {y.shape}")

    f = batch.freqs
    base = 1.0 + y / f
    if np.any(base <= 0.0):
        raise ValueError("Yield yields non-positive compounding base (1 + y/f <= 0)")

    # (N, M) vectorized power via exp(-u * ln(1 + y/f)) for high throughput
    ln_base = np.log(base)[:, None]
    df = np.where(batch.valid_mask, np.exp(-batch.exp_matrix * ln_base), 0.0)
    pv_mat = batch.cf_matrix * df

    dirty = pv_mat.sum(axis=1)
    clean = dirty - batch.accrued_100
    market_val = dirty * batch.face_values / 100.0

    inv_f_base = (1.0 / (f * base))[:, None]
    dp_dy = -(pv_mat * batch.exp_matrix * inv_f_base).sum(axis=1)
    d2p_dy2 = (
        pv_mat
        * batch.exp_matrix
        * (batch.exp_matrix + 1.0)
        * (inv_f_base**2)
    ).sum(axis=1)

    safe_dirty = np.where(dirty > 0.0, dirty, 1.0)
    mac_dur = np.where(dirty > 0.0, (pv_mat * batch.time_matrix).sum(axis=1) / safe_dirty, 0.0)
    mod_dur = np.where(dirty > 0.0, -dp_dy / safe_dirty, 0.0)
    conv = np.where(dirty > 0.0, d2p_dy2 / safe_dirty, 0.0)
    dv01 = -dp_dy * 1e-4

    return BatchValuationResult(
        bond_ids=batch.bond_ids,
        dirty_price=dirty,
        clean_price=clean,
        accrued_interest=batch.accrued_100.copy(),
        market_value=market_val,
        ytm=y.copy(),
        macaulay_duration=mac_dur,
        modified_duration=mod_dur,
        convexity=conv,
        dv01=dv01,
    )


def solve_batch_ytm(
    batch: PreparedBatch,
    target_dirty_prices: np.ndarray,
    initial_guess: float = 0.075,
    tol: float = 1e-11,
    max_iter: int = 40,
) -> np.ndarray:
    """Safeguarded vectorized log-price Newton-Raphson + bisection YTM solver."""
    target = np.asarray(target_dirty_prices, dtype=np.float64)
    n = batch.size
    f = batch.freqs
    lo = np.maximum(-f + 1e-4, -0.50)
    hi = np.full(n, 2.0, dtype=np.float64)
    y = np.full(n, initial_guess, dtype=np.float64)
    y = np.clip(y, lo + 1e-3, hi - 1e-3)
    ln_target = np.log(np.maximum(target, 1e-15))

    active = np.any(batch.valid_mask, axis=1) & (target > 0.0)
    for _ in range(max_iter):
        if not np.any(active):
            break
        base = 1.0 + y / f
        ln_base = np.log(base)[:, None]
        df = np.where(batch.valid_mask, np.exp(-batch.exp_matrix * ln_base), 0.0)
        pv_mat = batch.cf_matrix * df
        p = pv_mat.sum(axis=1)
        diff = p - target

        converged = np.abs(diff) <= tol
        active = active & ~converged
        if not np.any(active):
            break

        lo = np.where(active & (diff > 0.0), np.maximum(lo, y), lo)
        hi = np.where(active & (diff < 0.0), np.minimum(hi, y), hi)

        inv_f_base = (1.0 / (f * base))[:, None]
        dp = -(pv_mat * batch.exp_matrix * inv_f_base).sum(axis=1)

        with np.errstate(divide="ignore", invalid="ignore"):
            g = np.log(np.maximum(p, 1e-300)) - ln_target
            dg = dp / np.maximum(p, 1e-300)
            y_newton = np.where(dg != 0.0, y - g / dg, 0.5 * (lo + hi))
        in_bracket = (y_newton > lo) & (y_newton < hi)
        y_next = np.where(in_bracket, y_newton, 0.5 * (lo + hi))
        y = np.where(active, y_next, y)

    return y


def price_batch_from_curve(
    batch: PreparedBatch,
    market: MarketSnapshot,
    solve_ytm: bool = True,
) -> BatchValuationResult:
    """Vectorized curve discounting across N heterogeneous bonds + YTM & Greeks."""
    spreads = np.array(
        [market.credit_spreads_bps.get(r.upper(), 390.0) / 10000.0 for r in batch.ratings],
        dtype=np.float64,
    )
    t_flat = batch.time_matrix[batch.valid_mask]
    df_bench_flat = np.asarray(market.benchmark_curve.discount_factor(t_flat), dtype=np.float64)

    df_mat = np.zeros_like(batch.cf_matrix)
    df_mat[batch.valid_mask] = df_bench_flat
    df_mat = np.where(
        batch.valid_mask,
        df_mat * np.exp(-spreads[:, None] * batch.time_matrix),
        0.0,
    )

    pv_mat = batch.cf_matrix * df_mat
    dirty = pv_mat.sum(axis=1)
    clean = dirty - batch.accrued_100
    market_val = dirty * batch.face_values / 100.0

    if solve_ytm:
        ytm = solve_batch_ytm(batch, dirty)
        res = price_batch_from_yields(batch, ytm)
        return BatchValuationResult(
            bond_ids=batch.bond_ids,
            dirty_price=dirty,
            clean_price=clean,
            accrued_interest=batch.accrued_100.copy(),
            market_value=market_val,
            ytm=ytm,
            macaulay_duration=res.macaulay_duration,
            modified_duration=res.modified_duration,
            convexity=res.convexity,
            dv01=res.dv01,
        )

    safe_dirty = np.where(dirty > 0.0, dirty, 1.0)
    mac_dur = np.where(dirty > 0.0, (pv_mat * batch.time_matrix).sum(axis=1) / safe_dirty, 0.0)
    mod_dur = mac_dur  # continuous curve effective proxy when YTM solve is skipped
    conv = np.where(dirty > 0.0, (pv_mat * (batch.time_matrix**2)).sum(axis=1) / safe_dirty, 0.0)
    dv01 = dirty * mod_dur * 1e-4
    return BatchValuationResult(
        bond_ids=batch.bond_ids,
        dirty_price=dirty,
        clean_price=clean,
        accrued_interest=batch.accrued_100.copy(),
        market_value=market_val,
        ytm=np.zeros(batch.size, dtype=np.float64),
        macaulay_duration=mac_dur,
        modified_duration=mod_dur,
        convexity=conv,
        dv01=dv01,
    )
