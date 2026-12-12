"""
Sample data generator for the backtest dashboard.

Creates synthetic 15-minute OHLC CSV files (one per instrument) in the same layout as the real
exports the app reads:  Time (EET), Open, High, Low, Close  (weekends excluded).

Instruments: EURUSD, GBPUSD, USDJPY, AUDUSD, XAUUSD, US30, NAS100, SP500.

Note on volatility: `volatility` is the RELATIVE standard deviation of one 15-minute log return
(0.0004 = 0.04% per bar). The previous version mixed absolute values (USDJPY 0.045, XAUUSD 1.20)
with relative ones, which produced absurd moves for those two; they are converted here.
"""
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd

# start_price, relative per-bar volatility, (min, max) clip range, decimals
INSTRUMENTS = {
    "EURUSD": {"start_price": 1.0850, "volatility": 0.00035, "clip": (1.05, 1.12), "decimals": 5},
    "GBPUSD": {"start_price": 1.2800, "volatility": 0.00040, "clip": (1.25, 1.35), "decimals": 5},
    "USDJPY": {"start_price": 152.50, "volatility": 0.00030, "clip": (145.0, 160.0), "decimals": 3},
    "AUDUSD": {"start_price": 0.6550, "volatility": 0.00030, "clip": (0.62, 0.70), "decimals": 5},
    "XAUUSD": {"start_price": 2750.00, "volatility": 0.00040, "clip": (2500.0, 3000.0), "decimals": 2},
    "US30":   {"start_price": 42000.0, "volatility": 0.00040, "clip": (38000.0, 46000.0), "decimals": 2},
    "NAS100": {"start_price": 20500.0, "volatility": 0.00050, "clip": (17500.0, 23500.0), "decimals": 2},
    "SP500":  {"start_price": 5900.0, "volatility": 0.00040, "clip": (5200.0, 6500.0), "decimals": 2},
}


def generate_ohlc_data(symbol, start_price, volatility, start_date, end_date, clip=None, decimals=5, seed=None):
    """Generate synthetic 15-minute OHLC data with a geometric random walk (weekends removed)."""
    rng = np.random.default_rng(seed)
    time_index = pd.date_range(start=start_date, end=end_date, freq="15min")
    time_index = time_index[time_index.dayofweek < 5]
    n = len(time_index)

    returns = rng.normal(0, volatility, n)
    close = start_price * np.exp(np.cumsum(returns))
    if clip:
        close = np.clip(close, clip[0], clip[1])

    open_ = np.empty(n)
    open_[0] = start_price
    open_[1:] = close[:-1] * (1 + rng.normal(0, volatility * 0.3, n - 1))   # small gap vs the previous close

    # wicks are proportional to price (relative), so they scale from FX to indices
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, volatility * 0.5, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, volatility * 0.5, n)))

    df = pd.DataFrame({
        "Time (EET)": time_index.strftime("%Y.%m.%d %H:%M:%S"),
        "Open": open_, "High": high, "Low": low, "Close": close,
    })
    for col in ["Open", "High", "Low", "Close"]:
        df[col] = df[col].round(decimals)
    df["High"] = df[["Open", "Close", "High"]].max(axis=1)     # keep OHLC relationships valid
    df["Low"] = df[["Open", "Close", "Low"]].min(axis=1)
    return df


def save_instrument_data(symbol, cfg, out_dir=".", seed=None):
    start_date = datetime(2025, 1, 1, 0, 0, 0)
    end_date = datetime(2025, 12, 31, 23, 45, 0)
    print(f"Generating data for {symbol}...")
    df = generate_ohlc_data(symbol, cfg["start_price"], cfg["volatility"], start_date, end_date,
                            clip=cfg.get("clip"), decimals=cfg.get("decimals", 5), seed=seed)
    filename = os.path.join(out_dir, f"{symbol}_15 Mins_Bid_2025.01.01_2025.12.31.csv")
    df.to_csv(filename, index=False)
    print(f"  saved {filename} - {len(df)} bars, price range {df['Low'].min()} - {df['High'].max()}")
    return filename


def main(out_dir="."):
    print("=" * 60)
    print("SAMPLE DATA GENERATOR FOR BACKTEST STRATEGY")
    print("=" * 60)
    os.makedirs(out_dir, exist_ok=True)
    files = [save_instrument_data(sym, cfg, out_dir, seed=42 + i) for i, (sym, cfg) in enumerate(INSTRUMENTS.items())]
    print("=" * 60)
    print(f"Created {len(files)} CSV files (15-minute bars, 2025, weekends excluded).")
    print("Upload any of them in the dashboard with Data Source = 'Upload CSV'.")
    return files


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
