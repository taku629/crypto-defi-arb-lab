# crypto-defi-arb-lab

**Crypto & DeFi Quant lab on 5 years of real daily `BTC-USD` & `ETH-USD` prices (`1,827` days): Uniswap v3 Concentrated Liquidity (CLMM) math, exact pathwise Loss-Versus-Rebalancing (LVR, Milionis et al. 2022), Delta-Hedged LP P&L attribution, and Perpetual Futures Funding-Rate Basis Carry.**

## Modules

| Module | What it implements |
|---|---|
| `cryptolab.uniswap_v3` | Exact Uniswap v3 CLMM virtual reserves $(x(P), y(P))$, capital efficiency multiplier, analytical Pool Delta ($\Delta = x(P)$) & short Pool Gamma ($\Gamma = -\frac{L}{2P^{3/2}}$), pathwise **LVR**, and **Delta-Hedged LP** backtest with range recentering. |
| `cryptolab.funding_arb` | **Perpetual Futures Funding-Rate Basis Carry** (delta-neutral Long Spot / Short Perp) comparing Always-On Carry vs causally Regime-Filtered Carry (pauses when trailing 7-day funding turns negative), net of 4 bps exchange fees. |

## Verified Results (Real 5Y Crypto Spot: `2021-12-28` to `2026-12-28`, 1,827 days)

Reproduce all tables and SVG figures:

```bash
cryptolab run --csv data/crypto_spot_daily.csv --figures-dir docs/figures --out results
```

### 1. Uniswap v3 ETH/USDC CLMM — Fees vs LVR vs Delta-Hedged Net P&L

| Range Width | Capital Efficiency | Cumulative Fees | Cumulative LVR | Delta-Hedged Net P&L | Ann. Vol (Unhedged → Hedged) |
|---|---:|---:|---:|---:|---:|
| `±10% Narrow` | 20.4x | +611.3% | **-535.6%** | +70.3% | 61.3% → 11.0% |
| **`±25% Medium`** | **8.3x** | **+611.3%** | -232.6% | **+376.7%** | 24.9% → **2.3%** |
| `±50% Wide` | 4.2x | +424.2% | -114.8% | +308.5% | 21.7% → 1.1% |
| `Full Range v2` | 1.0x | +101.9% | -22.8% | +78.9% | 23.2% → 0.3% |

- Over-concentrating (`±10%`) explodes short-gamma **LVR (`-535.6%`)**, consuming nearly all fee income; moderate concentration (`±25%`) maximizes net risk-adjusted yield while delta-hedging collapses LP volatility by `>90%`.

![Uniswap v3 LVR Attribution](docs/figures/uniswap_v3_lvr_attribution.svg)

### 2. Delta-Neutral BTC Perp-Spot Funding Basis Carry (4 bps fees)

| Strategy | CAGR | Sharpe | Max Drawdown | Time Active |
|---|---:|---:|---:|---:|
| Always-On Funding Carry | +8.32% | 5.83 | -2.73% | 100.0% |
| **Regime-Filtered Carry (7d Trailing Filter)** | +7.67% | **6.11** | **-1.26%** | 69.3% |

![Perp Funding Carry](docs/figures/perp_funding_carry.svg)

### 3. Real Exchange Validation — OKX `BTC-USDT-SWAP` 8-Hour Settled Funding Rates (`data/okx_btc_funding_rates.csv`)

- **294 real 8-hour settlements (`2026-09-22` to `2026-12-29`, 98 days)**: Mean `+0.378 bps / 8h` (`+4.14%` annualized), `79.9%` positive settlements.
- **Always-On Carry (2 bps maker/leg)**: Cumulative `+1.08%`, MaxDD `-0.04%` — outperforming naive 3-day switching (`+0.83%`, MaxDD `-0.17%`) because unnecessary exit/re-entry fees exceed brief negative funding prints.

## Quick Start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
ruff check src tests && pytest -v
cryptolab run --csv data/crypto_spot_daily.csv --figures-dir docs/figures --out results
```
