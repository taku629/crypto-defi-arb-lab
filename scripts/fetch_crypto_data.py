"""Fetch 5 years of real BTC-USD and ETH-USD daily close prices via yfinance."""

from __future__ import annotations

import csv
from pathlib import Path

import yfinance as yf

TICKERS = ["BTC-USD", "ETH-USD"]


def main() -> None:
    df = yf.download(TICKERS, period="5y", auto_adjust=True, progress=False)["Close"]
    df = df[TICKERS].dropna()

    out_path = Path("data/crypto_spot_daily.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["date", "BTC", "ETH"])
        for dt, row in df.iterrows():
            writer.writerow([dt.strftime("%Y-%m-%d"), f"{float(row['BTC-USD']):.2f}", f"{float(row['ETH-USD']):.2f}"])

    print(
        f"Saved {len(df)} daily crypto bars ({df.index[0].strftime('%Y-%m-%d')} to "
        f"{df.index[-1].strftime('%Y-%m-%d')}) to {out_path}"
    )


if __name__ == "__main__":
    main()
