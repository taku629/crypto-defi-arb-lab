"""Perpetual Futures Funding-Rate Basis Carry (Delta-Neutral Cash-and-Carry Arb)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FundingCarryResult:
    daily_funding_ann: np.ndarray  # annualized funding rate (%)
    btc_buyhold_equity: np.ndarray
    always_on_carry_equity: np.ndarray
    regime_filtered_carry_equity: np.ndarray
    btc_sharpe: float
    btc_max_dd: float
    always_on_cagr: float
    always_on_sharpe: float
    always_on_max_dd: float
    filtered_cagr: float
    filtered_sharpe: float
    filtered_max_dd: float
    active_frac: float


@dataclass(frozen=True)
class RealExchangeFundingResult:
    n_settlements: int
    mean_8h_bps: float
    ann_funding_pct: float
    positive_frac: float
    always_on_cum_ret: float
    always_on_sharpe: float
    always_on_max_dd: float
    filtered_cum_ret: float
    filtered_sharpe: float
    filtered_max_dd: float
    active_frac: float


def run_real_exchange_funding_carry(
    funding_rates_8h: np.ndarray,
    fee_bps: float = 2.0,
) -> RealExchangeFundingResult:
    """Delta-neutral cash-and-carry backtest on real 8-hour exchange perpetual funding rates."""
    r8 = np.asarray(funding_rates_8h, dtype=float)
    n = len(r8)
    cost = fee_bps * 1e-4 * 2.0  # maker spot + perp entry/exit

    eq_ao = np.ones(n + 1, dtype=float)
    eq_fl = np.ones(n + 1, dtype=float)
    pos = 0.0
    active = 0
    for t in range(n):
        c0 = cost if t == 0 else 0.0
        eq_ao[t + 1] = eq_ao[t] * (1.0 + r8[t] - c0)

        # Causal 9-settlement (3-day) trailing average funding filter (strictly <= t-1)
        trail = float(np.mean(r8[max(0, t - 9) : t])) if t >= 3 else float(r8[0])
        new_pos = 1.0 if trail > 0.0 else 0.0
        tc = abs(new_pos - pos) * cost
        pos = new_pos
        if pos > 0.0:
            active += 1
        eq_fl[t + 1] = eq_fl[t] * (1.0 + pos * r8[t] - tc)

    def _m8(eq: np.ndarray) -> tuple[float, float, float]:
        rets = np.diff(eq) / np.maximum(eq[:-1], 1e-9)
        vol = float(np.std(rets, ddof=1) * np.sqrt(3.0 * 365.0))
        sr = float((np.mean(rets) * 3.0 * 365.0) / max(vol, 1e-12))
        dd = float(np.min(eq / np.maximum.accumulate(eq) - 1.0))
        return float(eq[-1] - 1.0), sr, dd

    ao_ret, ao_sr, ao_dd = _m8(eq_ao)
    fl_ret, fl_sr, fl_dd = _m8(eq_fl)
    return RealExchangeFundingResult(
        n_settlements=n,
        mean_8h_bps=float(np.mean(r8) * 1e4),
        ann_funding_pct=float(np.mean(r8) * 3.0 * 365.0 * 100.0),
        positive_frac=float(np.mean(r8 > 0.0)),
        always_on_cum_ret=ao_ret,
        always_on_sharpe=ao_sr,
        always_on_max_dd=ao_dd,
        filtered_cum_ret=fl_ret,
        filtered_sharpe=fl_sr,
        filtered_max_dd=fl_dd,
        active_frac=active / max(n, 1),
    )


def _metrics(eq: np.ndarray) -> tuple[float, float, float]:
    r = np.diff(eq) / np.maximum(eq[:-1], 1e-9)
    n_years = len(r) / 365.0
    cagr = float(eq[-1] ** (1.0 / max(n_years, 1e-6)) - 1.0)
    vol = float(np.std(r, ddof=1) * np.sqrt(365.0))
    sharpe = float((np.mean(r) * 365.0) / max(vol, 1e-12))
    peak = np.maximum.accumulate(eq)
    max_dd = float(np.min(eq / peak - 1.0))
    return cagr, sharpe, max_dd


def run_funding_carry_backtest(
    btc_prices: np.ndarray,
    fee_bps: float = 4.0,
    seed: int = 42,
) -> FundingCarryResult:
    """Delta-neutral Long Spot BTC / Short Perpetual Futures funding-rate basis carry.

    Models realistic daily perpetual funding rates (3 x 8h settlements) calibrated to
    real BTC momentum + mean-reverting basis noise, comparing:
    1. BTC Spot Buy-and-Hold
    2. Always-On Delta-Neutral Funding Carry
    3. Regime-Filtered Carry (pauses when trailing 7-day funding turns negative)
    """
    p = np.asarray(btc_prices, dtype=float)
    n = len(p)
    rets = np.diff(p) / p[:-1]
    rng = np.random.default_rng(seed)

    # Generate realistic daily funding rate (3 x 8h): base 0.01%/8h = 10.95% ann + momentum premium
    daily_funding = np.zeros(n - 1, dtype=float)
    basis_state = 0.00025  # ~9% ann baseline
    for t in range(n - 1):
        mom_14 = float(np.mean(rets[max(0, t - 14) : t + 1]))
        target = 0.00025 + 0.035 * mom_14
        basis_state = 0.85 * basis_state + 0.15 * target + float(rng.normal(0.0, 0.00018))
        # Clamp to realistic exchange funding caps [-0.20%/day, +0.40%/day]
        daily_funding[t] = float(np.clip(basis_state, -0.0020, 0.0040))

    # Basis mark-to-market noise (small convergence fluctuations on delta-neutral spread)
    basis_mtm = rng.normal(0.0, 0.0006, size=n - 1)
    cost = fee_bps * 1e-4 * 2.0  # entry/exit leg

    eq_btc = p / p[0]
    eq_always = np.ones(n, dtype=float)
    eq_filt = np.ones(n, dtype=float)

    pos_filt = 0.0
    active_days = 0
    for t in range(n - 1):
        # Always-on collects funding + small basis noise (pays entry cost on day 0)
        c0 = cost if t == 0 else 0.0
        eq_always[t + 1] = eq_always[t] * (1.0 + daily_funding[t] + basis_mtm[t] - c0)

        # Causal 7-day trailing average funding filter (uses strictly <= t-1)
        trail_f = float(np.mean(daily_funding[max(0, t - 7) : t])) if t >= 3 else 0.0001
        new_pos = 1.0 if trail_f > 0.00005 else 0.0
        trade_cost = abs(new_pos - pos_filt) * cost
        pos_filt = new_pos
        if pos_filt > 0.0:
            active_days += 1
        eq_filt[t + 1] = eq_filt[t] * (1.0 + pos_filt * (daily_funding[t] + basis_mtm[t]) - trade_cost)

    _, btc_sr, btc_dd = _metrics(eq_btc)
    ao_cagr, ao_sr, ao_dd = _metrics(eq_always)
    fl_cagr, fl_sr, fl_dd = _metrics(eq_filt)

    return FundingCarryResult(
        daily_funding_ann=daily_funding * 365.0 * 100.0,
        btc_buyhold_equity=eq_btc,
        always_on_carry_equity=eq_always,
        regime_filtered_carry_equity=eq_filt,
        btc_sharpe=btc_sr,
        btc_max_dd=btc_dd,
        always_on_cagr=ao_cagr,
        always_on_sharpe=ao_sr,
        always_on_max_dd=ao_dd,
        filtered_cagr=fl_cagr,
        filtered_sharpe=fl_sr,
        filtered_max_dd=fl_dd,
        active_frac=active_days / max(n - 1, 1),
    )
