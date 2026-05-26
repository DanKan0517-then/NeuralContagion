"""
01_data_collection.py
=====================
NeuralContagionFinal — Step 1
Downloads daily exchange-rate data for 10 currency pairs from Yahoo Finance,
computes log-returns, rolling volatility, lagged returns, and shock flags.

Saved outputs  →  data/
    raw_prices.csv
    returns.csv
    features.csv          (multi-index: currency × feature)
"""

import os, warnings
import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta

warnings.filterwarnings("ignore")

# ── Config ────────────────────────────────────────────────────────────────────
CURRENCIES = {
    "USDINR": "INR=X",
    "EURUSD": "EURUSD=X",
    "GBPUSD": "GBPUSD=X",
    "JPYUSD": "JPY=X",
    "AUDUSD": "AUDUSD=X",
    "USDCAD": "CAD=X",
    "USDCHF": "CHF=X",
    "NZDUSD": "NZDUSD=X",
    "USDCNY": "CNY=X",
    "USDBRL": "BRL=X",
}

END_DATE          = datetime.today().strftime("%Y-%m-%d")
START_DATE        = (datetime.today() - timedelta(days=5 * 365)).strftime("%Y-%m-%d")
VOLATILITY_WINDOW = 10      # rolling std window (trading days)
SHOCK_MULTIPLIER  = 1.5     # |ret| > k * vol  →  shock = 1
DATA_DIR          = "data"


# ── Helpers ───────────────────────────────────────────────────────────────────
def fetch_prices(currencies, start, end):
    print("\n[1/4] Downloading prices from Yahoo Finance …")
    frames = {}
    for name, ticker in currencies.items():
        print(f"   ↓  {name:<10} ({ticker})", end="  ")
        try:
            df = yf.download(ticker, start=start, end=end,
                             progress=False, auto_adjust=True)
            if df.empty:
                print("⚠  no data — skipped")
                continue
            frames[name] = df["Close"].squeeze()
            print(f"✓  {len(frames[name])} rows")
        except Exception as e:
            print(f"✗  {e}")
    prices = pd.DataFrame(frames)
    prices.index = pd.to_datetime(prices.index)
    prices.index.name = "Date"
    return prices


def compute_returns(prices):
    return np.log(prices / prices.shift(1)).dropna()


def compute_features(returns, vol_win, shock_mult):
    print("[2/4] Engineering features …")
    cols = {}
    for ccy in returns.columns:
        r = returns[ccy]
        v = r.rolling(vol_win).std()
        cols[(ccy, "return")]        = r
        cols[(ccy, "volatility")]    = v
        cols[(ccy, "lagged_return")] = r.shift(1)
        cols[(ccy, "shock")]         = (r.abs() > shock_mult * v).astype(int)
    feat = pd.DataFrame(cols)
    feat.columns = pd.MultiIndex.from_tuples(feat.columns,
                                             names=["currency", "feature"])
    feat.dropna(inplace=True)
    return feat


def save_all(prices, returns, features):
    print("[3/4] Saving …")
    os.makedirs(DATA_DIR, exist_ok=True)
    prices.to_csv(f"{DATA_DIR}/raw_prices.csv")
    returns.to_csv(f"{DATA_DIR}/returns.csv")
    features.to_csv(f"{DATA_DIR}/features.csv")
    print(f"   ✓  raw_prices  {prices.shape}")
    print(f"   ✓  returns     {returns.shape}")
    print(f"   ✓  features    {features.shape}")


def summary(prices, returns, features):
    print("\n[4/4] Summary")
    print("─" * 52)
    print(f"  Date range : {returns.index[0].date()} → {returns.index[-1].date()}")
    print(f"  Currencies : {list(prices.columns)}")
    print(f"  Total rows : {len(features)}")
    shocks = features.xs("shock", axis=1, level="feature")
    print("\n  Shock events per currency:")
    for c in shocks.columns:
        n = int(shocks[c].sum())
        print(f"    {c:<10}  {n:4d}  ({n/len(shocks)*100:.1f}%)")
    print("─" * 52)


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  NeuralContagionFinal — Step 1: Data Collection")
    print("=" * 60)
    prices   = fetch_prices(CURRENCIES, START_DATE, END_DATE)
    returns  = compute_returns(prices)
    features = compute_features(returns, VOLATILITY_WINDOW, SHOCK_MULTIPLIER)
    save_all(prices, returns, features)
    summary(prices, returns, features)
    print("\n✅  Done — run 02_graph_construction.py next\n")
    return prices, returns, features


if __name__ == "__main__":
    main()
