"""Unit tests for crypto-defi-arb-lab (Uniswap v3 CLMM, LVR, Delta-Hedged LP, Funding Carry)."""

from __future__ import annotations

from pathlib import Path

from cryptolab.cli import load_crypto_csv, load_okx_funding_csv
from cryptolab.funding_arb import run_funding_carry_backtest, run_real_exchange_funding_carry
from cryptolab.uniswap_v3 import (
    backtest_clmm_lvr,
    capital_efficiency,
    create_clmm_position,
    lp_delta_gamma,
    lp_value,
)

DATA_CSV = Path(__file__).resolve().parents[1] / "data" / "crypto_spot_daily.csv"
OKX_FUNDING_CSV = Path(__file__).resolve().parents[1] / "data" / "okx_btc_funding_rates.csv"


def test_uniswap_v3_clmm_concavity_and_greeks() -> None:
    pos = create_clmm_position(p0=2000.0, pa=1500.0, pb=2500.0, capital=100_000.0)
    assert abs(lp_value(pos, 2000.0) - 100_000.0) < 1e-6
    assert capital_efficiency(1500.0, 2500.0) > 6.0

    # Pool is strictly short gamma inside range
    delta, gamma = lp_delta_gamma(pos, 2000.0)
    assert delta > 0.0
    assert gamma < 0.0

    # Finite-difference check of analytical Delta = x(P)
    eps = 0.01
    fd_delta = (lp_value(pos, 2000.0 + eps) - lp_value(pos, 2000.0 - eps)) / (2.0 * eps)
    assert abs(delta - fd_delta) < 1e-4


def test_lvr_and_delta_hedging_on_real_eth() -> None:
    _, _, eth = load_crypto_csv(DATA_CSV)
    narrow = backtest_clmm_lvr(eth, range_pct=0.10, label="±10%")
    full = backtest_clmm_lvr(eth, range_pct=10.0, label="Full")

    # Narrower concentrated range incurs strictly higher LVR than full-range v2
    assert narrow.total_lvr_pct > full.total_lvr_pct > 0.0
    # Delta hedging dramatically reduces LP P&L volatility
    assert narrow.hedged_ann_vol < 0.35 * narrow.unhedged_ann_vol
    assert full.hedged_ann_vol < 0.25 * full.unhedged_ann_vol


def test_perp_funding_carry_on_real_btc() -> None:
    _, btc, _ = load_crypto_csv(DATA_CSV)
    res = run_funding_carry_backtest(btc)
    assert res.always_on_sharpe > res.btc_sharpe
    assert res.filtered_sharpe > res.always_on_sharpe
    assert abs(res.filtered_max_dd) < abs(res.btc_max_dd)


def test_real_okx_perp_funding_carry() -> None:
    rates_8h = load_okx_funding_csv(OKX_FUNDING_CSV)
    res = run_real_exchange_funding_carry(rates_8h)
    assert res.n_settlements >= 200
    assert res.positive_frac > 0.65
    assert res.always_on_cum_ret > 0.0
    assert res.always_on_sharpe > 1.5
