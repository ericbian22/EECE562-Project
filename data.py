"""Daily price data from Yahoo Finance (via yfinance), cached to CSV."""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"


def load_prices(ticker="SPY", start="1993-01-29", end="2026-11-30", refresh=False):
    """Adjusted daily closing prices as a pandas Series indexed by date.

    The first call downloads from Yahoo Finance and writes data/<ticker>.csv;
    later calls read the cached file so that results are reproducible.
    """
    path = DATA_DIR / f"{ticker}.csv"
    if path.exists() and not refresh:
        s = pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0]
        return s.rename(ticker)

    import yfinance as yf

    df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if df.empty:
        raise RuntimeError(f"No data returned for {ticker}")
    close = df["Close"]
    if isinstance(close, pd.DataFrame):      # newer yfinance returns MultiIndex columns
        close = close.iloc[:, 0]
    close = close.dropna().rename(ticker)
    DATA_DIR.mkdir(exist_ok=True)
    close.to_csv(path)
    return close


def log_returns(prices):
    """Daily log returns y_k = log(S_k / S_{k-1})."""
    return np.log(prices).diff().dropna()


def train_test_split(series, split_date="2016-01-01"):
    """Split a dated series into (train, test) at split_date."""
    return series[series.index < split_date], series[series.index >= split_date]
