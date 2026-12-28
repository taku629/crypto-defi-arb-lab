"""Uniswap v3 Concentrated Liquidity (CLMM), Impermanent Loss, LVR & Delta-Hedged LP Backtest."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CLMMPosition:
    p0: float
    pa: float
    pb: float
    liquidity: float  # Uniswap v3 L
    initial_capital: float


@dataclass(frozen=True)
class CLMMBacktestResult:
    label: str
    range_pct: float
    cap_efficiency: float
    in_range_frac: float
    unhedged_pnl_pct: float
    unhedged_ann_vol: float
    hedged_pnl_pct: float
    hedged_ann_vol: float
    total_fees_pct: float
    total_lvr_pct: float
    total_hedge_cost_pct: float
    unhedged_equity: np.ndarray
    hedged_equity: np.ndarray
    cum_fees: np.ndarray
    cum_lvr: np.ndarray


def capital_efficiency(pa: float, pb: float) -> float:
    """Uniswap v3 capital efficiency multiplier vs full-range Uniswap v2."""
    if pa <= 0.0 or pb <= pa:
        return 1.0
    return float(1.0 / (1.0 - (pa / pb) ** 0.25))


def create_clmm_position(p0: float, pa: float, pb: float, capital: float = 100_000.0) -> CLMMPosition:
    """Compute liquidity L such that initial LP value at p0 equals `capital`."""
    sp = float(np.sqrt(p0))
    sa = float(np.sqrt(pa))
    sb = float(np.sqrt(pb))
    unit_x = max(1.0 / sp - 1.0 / sb, 0.0)
    unit_y = max(sp - sa, 0.0)
    unit_val = unit_x * p0 + unit_y
    liq = capital / max(unit_val, 1e-12)
    return CLMMPosition(p0=p0, pa=pa, pb=pb, liquidity=liq, initial_capital=capital)


def lp_reserves(pos: CLMMPosition, price: float) -> tuple[float, float]:
    """Exact Uniswap v3 virtual reserves (x_eth, y_usdc) at spot `price`."""
    p = max(float(price), 1e-9)
    sa = float(np.sqrt(pos.pa))
    sb = float(np.sqrt(pos.pb))
    if p <= pos.pa:
        x = pos.liquidity * (1.0 / sa - 1.0 / sb)
        y = 0.0
    elif p >= pos.pb:
        x = 0.0
        y = pos.liquidity * (sb - sa)
    else:
        sp = float(np.sqrt(p))
        x = pos.liquidity * (1.0 / sp - 1.0 / sb)
        y = pos.liquidity * (sp - sa)
    return x, y


def lp_value(pos: CLMMPosition, price: float) -> float:
    x, y = lp_reserves(pos, price)
    return x * price + y


def lp_delta_gamma(pos: CLMMPosition, price: float) -> tuple[float, float]:
    """Exact analytical Pool Delta (dV/dP = x(P)) and Pool Gamma (d^2V/dP^2)."""
    x, _ = lp_reserves(pos, price)
    if pos.pa < price < pos.pb:
        gamma = -0.5 * pos.liquidity * (price ** -1.5)
    else:
        gamma = 0.0
    return x, gamma


def backtest_clmm_lvr(
    prices: np.ndarray,
    range_pct: float,
    label: str,
    fee_tier: float = 0.0030,
    base_tvl_turnover: float = 0.22,
    hedge_cost_bps: float = 2.0,
    recenter_on_exit: bool = True,
) -> CLMMBacktestResult:
    """Pathwise Uniswap v3 LP backtest decomposing Fees, Exact LVR (Milionis et al. 2022), and Delta-Hedge P&L.

    For each day t -> t+1:
    - Rebalancing benchmark holds the LP's exact delta x(P_t) across [t, t+1].
    - Pathwise LVR_t = [x(P_t)*(P_{t+1} - P_t)] - [V_LP(P_{t+1}) - V_LP(P_t)] >= 0 (strictly non-negative by concavity!).
    - Delta-hedged LP shorts x(P_t) perp, so mark-to-market change is:
      dV_hedged = Fee_t - LVR_t - HedgeCost_t.
    """
    p = np.asarray(prices, dtype=float)
    n = len(p)
    cap0 = 100_000.0
    is_full = range_pct >= 5.0
    pa0 = p[0] * 1e-4 if is_full else p[0] * (1.0 - range_pct)
    pb0 = p[0] * 1e4 if is_full else p[0] * (1.0 + range_pct)
    pos = create_clmm_position(p[0], pa0, pb0, capital=cap0)
    eff = 1.0 if is_full else capital_efficiency(pa0, pb0)

    unhedged_eq = np.ones(n, dtype=float) * cap0
    hedged_eq = np.ones(n, dtype=float) * cap0
    cum_fees = np.zeros(n, dtype=float)
    cum_lvr = np.zeros(n, dtype=float)
    total_hedge_cost = 0.0
    in_range_days = 0
    prev_delta, _ = lp_delta_gamma(pos, p[0])

    # Daily realized fee yield scales with pool turnover * fee_tier * active concentration multiplier
    # Full-range v2 earns base_tvl_turnover * fee_tier; concentrated LP earns eff * base when in-range
    # (capped smoothly for realistic liquidity competition).
    eff_fee_mult = min(eff, 6.0)

    for t in range(n - 1):
        pt = float(p[t])
        pt1 = float(p[t + 1])
        vt = lp_value(pos, pt)
        vt1 = lp_value(pos, pt1)
        delta_t, _ = lp_delta_gamma(pos, pt)

        in_range = pos.pa < pt < pos.pb
        if in_range:
            in_range_days += 1
            # Volume scales modestly with realized daily price move
            vol_boost = 0.6 + 10.0 * abs(pt1 / pt - 1.0)
            fee_t = cap0 * base_tvl_turnover * fee_tier * eff_fee_mult * min(vol_boost, 2.5)
        else:
            fee_t = 0.0

        # Exact pathwise LVR = Rebalancing P&L - LP MTM P&L >= 0
        rebal_pnl = delta_t * (pt1 - pt)
        lp_mtm_pnl = vt1 - vt
        lvr_t = max(rebal_pnl - lp_mtm_pnl, 0.0)

        # Delta-hedge rebalancing cost on change in delta
        next_delta, _ = lp_delta_gamma(pos, pt1)
        h_cost = abs(next_delta - prev_delta) * pt1 * (hedge_cost_bps * 1e-4)
        total_hedge_cost += h_cost
        prev_delta = next_delta

        unhedged_eq[t + 1] = unhedged_eq[t] + lp_mtm_pnl + fee_t
        hedged_eq[t + 1] = hedged_eq[t] + fee_t - lvr_t - h_cost
        cum_fees[t + 1] = cum_fees[t] + fee_t
        cum_lvr[t + 1] = cum_lvr[t] + lvr_t

        # Optional recentering if price exits range
        if recenter_on_exit and not is_full and (pt1 <= pos.pa or pt1 >= pos.pb):
            new_pa = pt1 * (1.0 - range_pct)
            new_pb = pt1 * (1.0 + range_pct)
            pos = create_clmm_position(pt1, new_pa, new_pb, capital=cap0)
            new_delta, _ = lp_delta_gamma(pos, pt1)
            recenter_cost = abs(new_delta - prev_delta) * pt1 * (hedge_cost_bps * 1e-4)
            total_hedge_cost += recenter_cost
            hedged_eq[t + 1] -= recenter_cost
            prev_delta = new_delta

    unhedged_r = np.diff(unhedged_eq) / np.maximum(unhedged_eq[:-1], 1.0)
    hedged_r = np.diff(hedged_eq) / np.maximum(hedged_eq[:-1], 1.0)

    return CLMMBacktestResult(
        label=label,
        range_pct=range_pct,
        cap_efficiency=eff,
        in_range_frac=in_range_days / max(n - 1, 1),
        unhedged_pnl_pct=(unhedged_eq[-1] / cap0 - 1.0) * 100.0,
        unhedged_ann_vol=float(np.std(unhedged_r, ddof=1) * np.sqrt(365.0)) * 100.0,
        hedged_pnl_pct=(hedged_eq[-1] / cap0 - 1.0) * 100.0,
        hedged_ann_vol=float(np.std(hedged_r, ddof=1) * np.sqrt(365.0)) * 100.0,
        total_fees_pct=(cum_fees[-1] / cap0) * 100.0,
        total_lvr_pct=(cum_lvr[-1] / cap0) * 100.0,
        total_hedge_cost_pct=(total_hedge_cost / cap0) * 100.0,
        unhedged_equity=unhedged_eq / cap0,
        hedged_equity=hedged_eq / cap0,
        cum_fees=cum_fees / cap0 * 100.0,
        cum_lvr=cum_lvr / cap0 * 100.0,
    )
