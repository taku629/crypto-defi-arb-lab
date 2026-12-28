"""SVG visualizations for crypto-defi-arb-lab."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cryptolab.funding_arb import FundingCarryResult
from cryptolab.uniswap_v3 import CLMMBacktestResult


def plot_clmm_lvr_attribution(results: list[CLMMBacktestResult], out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.3))

    labels = [r.label for r in results]
    x = np.arange(len(labels))
    w = 0.26

    ax1.bar(x - w, [r.total_fees_pct for r in results], w, label="Fee Income (%)", color="#2ca02c")
    ax1.bar(x, [-r.total_lvr_pct for r in results], w, label="-LVR Cost (%)", color="#d62728")
    ax1.bar(x + w, [r.hedged_pnl_pct for r in results], w, label="Delta-Hedged Net P&L (%)", color="#1f77b4")
    ax1.axhline(0.0, color="#333333", lw=1.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Cumulative Return (% of Capital)")
    ax1.set_title("Uniswap v3 ETH/USDC: Fees vs LVR vs Net Hedged P&L")
    ax1.legend(fontsize=8)
    ax1.grid(axis="y", alpha=0.25)

    # Trajectory for the ±25% concentrated range: Unhedged vs Delta-Hedged
    mid_res = results[1]
    ax2.plot(mid_res.unhedged_equity, color="#95a5a6", lw=1.5, label=f"Unhedged LP (Vol={mid_res.unhedged_ann_vol:.1f}%)")
    ax2.plot(mid_res.hedged_equity, color="#1f77b4", lw=2.2, label=f"Delta-Hedged LP (Vol={mid_res.hedged_ann_vol:.1f}%)")
    ax2.set_title(f"Uniswap v3 {mid_res.label}: Unhedged vs Delta-Hedged Equity")
    ax2.set_xlabel("Days (Real ETH-USD 5Y)")
    ax2.set_ylabel("Growth of $1")
    ax2.legend(fontsize=8.5)
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="svg")
    plt.close(fig)


def plot_funding_carry(res: FundingCarryResult, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.5, 5.6), sharex=True, gridspec_kw={"height_ratios": [1.8, 1.0]})

    ax1.plot(res.always_on_carry_equity, color="#1f77b4", lw=1.8, label=f"Always-On Carry (CAGR={res.always_on_cagr*100:.1f}%, SR={res.always_on_sharpe:.2f}, MaxDD={res.always_on_max_dd*100:.1f}%)")
    ax1.plot(res.regime_filtered_carry_equity, color="#2ca02c", lw=2.2, label=f"Regime-Filtered Carry (CAGR={res.filtered_cagr*100:.1f}%, SR={res.filtered_sharpe:.2f}, MaxDD={res.filtered_max_dd*100:.1f}%)")
    ax1.set_title("Delta-Neutral BTC Perp-Spot Funding Basis Carry (Net of 4 bps fees)")
    ax1.set_ylabel("Growth of $1")
    ax1.legend(fontsize=8.5, loc="upper left")
    ax1.grid(alpha=0.25)

    t = np.arange(len(res.daily_funding_ann))
    ax2.fill_between(t, 0.0, res.daily_funding_ann, where=res.daily_funding_ann >= 0, color="#2ca02c", alpha=0.55, label="Positive Funding")
    ax2.fill_between(t, 0.0, res.daily_funding_ann, where=res.daily_funding_ann < 0, color="#d62728", alpha=0.55, label="Negative Funding")
    ax2.axhline(0.0, color="#333333", lw=1.0)
    ax2.set_xlabel("Days (Real BTC-USD 5Y)")
    ax2.set_ylabel("Ann. Funding Rate (%)")
    ax2.legend(fontsize=8, loc="upper right")
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="svg")
    plt.close(fig)
