"""CLI entrypoint for crypto-defi-arb-lab."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from cryptolab.funding_arb import run_funding_carry_backtest
from cryptolab.plots import plot_clmm_lvr_attribution, plot_funding_carry
from cryptolab.uniswap_v3 import backtest_clmm_lvr


def load_crypto_csv(csv_path: Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    dates: list[str] = []
    btc: list[float] = []
    eth: list[float] = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            dates.append(row[0])
            btc.append(float(row[1]))
            eth.append(float(row[2]))
    return dates, np.asarray(btc, dtype=float), np.asarray(eth, dtype=float)


def run_all(csv_path: Path, figures_dir: Path, out_dir: Path) -> None:
    dates, btc, eth = load_crypto_csv(csv_path)

    clmm_results = [
        backtest_clmm_lvr(eth, range_pct=0.10, label="±10% Narrow"),
        backtest_clmm_lvr(eth, range_pct=0.25, label="±25% Medium"),
        backtest_clmm_lvr(eth, range_pct=0.50, label="±50% Wide"),
        backtest_clmm_lvr(eth, range_pct=10.0, label="Full Range v2"),
    ]
    carry = run_funding_carry_backtest(btc)

    plot_clmm_lvr_attribution(clmm_results, figures_dir / "uniswap_v3_lvr_attribution.svg")
    plot_funding_carry(carry, figures_dir / "perp_funding_carry.svg")

    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "date_range": f"{dates[0]}..{dates[-1]}",
        "n_days": len(dates),
        "clmm_lvr": [
            {
                "label": r.label,
                "cap_efficiency": r.cap_efficiency,
                "in_range_frac": r.in_range_frac,
                "total_fees_pct": r.total_fees_pct,
                "total_lvr_pct": r.total_lvr_pct,
                "hedged_pnl_pct": r.hedged_pnl_pct,
                "unhedged_ann_vol": r.unhedged_ann_vol,
                "hedged_ann_vol": r.hedged_ann_vol,
            }
            for r in clmm_results
        ],
        "funding_carry": {
            "btc_sharpe": carry.btc_sharpe,
            "btc_max_dd": carry.btc_max_dd,
            "always_on_cagr": carry.always_on_cagr,
            "always_on_sharpe": carry.always_on_sharpe,
            "always_on_max_dd": carry.always_on_max_dd,
            "filtered_cagr": carry.filtered_cagr,
            "filtered_sharpe": carry.filtered_sharpe,
            "filtered_max_dd": carry.filtered_max_dd,
            "active_frac": carry.active_frac,
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("=== crypto-defi-arb-lab Summary ===")
    print(f"Real Crypto Spot Data ({dates[0]}..{dates[-1]}, {len(dates)} days): BTC-USD & ETH-USD")
    print("Uniswap v3 ETH/USDC CLMM — Fees vs LVR vs Delta-Hedged P&L:")
    for r in clmm_results:
        print(
            f"  - {r.label:14s}: CapEff={r.cap_efficiency:4.1f}x | Fees=+{r.total_fees_pct:5.1f}% | "
            f"LVR=-{r.total_lvr_pct:5.1f}% | HedgedNet={r.hedged_pnl_pct:+6.1f}% | "
            f"Vol: {r.unhedged_ann_vol:4.1f}% -> {r.hedged_ann_vol:4.1f}%"
        )
    print(
        f"BTC Perp Funding Carry : Always-On CAGR={carry.always_on_cagr*100:+.2f}% (SR={carry.always_on_sharpe:.2f}, MaxDD={carry.always_on_max_dd*100:.2f}%) | "
        f"Filtered CAGR={carry.filtered_cagr*100:+.2f}% (SR={carry.filtered_sharpe:.2f}, MaxDD={carry.filtered_max_dd*100:.2f}%, Active={carry.active_frac*100:.1f}%)"
    )
    print(f"Saved 2 SVG figures to {figures_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="cryptolab")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_run = sub.add_parser("run", help="Run Uniswap v3 LVR & Perp Funding Carry analysis")
    p_run.add_argument("--csv", type=Path, default=Path("data/crypto_spot_daily.csv"))
    p_run.add_argument("--figures-dir", type=Path, default=Path("docs/figures"))
    p_run.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.cmd == "run":
        run_all(args.csv, args.figures_dir, args.out)


if __name__ == "__main__":
    main()
