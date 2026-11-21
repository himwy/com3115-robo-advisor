"""Market data: download from Yahoo Finance, cache to CSV, load for the models.

The repository ships a CSV snapshot so that the analysis, the tests and the
live demo all work without internet access and give identical numbers. The API
can refresh the snapshot from Yahoo Finance on demand (``refresh_snapshot``);
if the download fails the existing snapshot is kept.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .config import (
    DATA_DIR,
    DATA_META_JSON,
    MACRO_CSV,
    MACRO_TICKERS,
    PRICES_CSV,
    START_DATE,
    TICKERS,
    TRADING_DAYS,
)


def _download(tickers: list[str], start: str, end: str | None = None) -> pd.DataFrame:
    """Daily close prices for ``tickers`` (dividend- and split-adjusted)."""
    import yfinance as yf  # imported lazily: only needed when refreshing

    raw = yf.download(
        tickers,
        start=start,
        end=end,
        auto_adjust=True,      # adjusted close = total-return price series
        progress=False,
        threads=True,
        group_by="column",
    )
    if raw is None or raw.empty:
        raise RuntimeError("Yahoo Finance returned no data")
    close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
    if not isinstance(raw.columns, pd.MultiIndex):
        close.columns = tickers
    close.index = pd.to_datetime(close.index).tz_localize(None)
    close.index.name = "date"
    return close.sort_index()


def refresh_snapshot(start: str = START_DATE, end: str | None = None) -> dict:
    """Download fresh prices and overwrite the CSV snapshot. Returns metadata."""
    prices = _download(list(TICKERS), start, end)
    missing = [t for t in TICKERS if t not in prices.columns or prices[t].dropna().empty]
    if missing:
        raise RuntimeError(f"No price history for {missing}")
    prices = prices[list(TICKERS)].dropna(how="all").ffill().dropna()

    macro = _download(list(MACRO_TICKERS), start, end)
    macro = macro.reindex(prices.index).ffill().bfill()
    macro.columns = [c.replace("^", "") for c in macro.columns]

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    prices.round(6).to_csv(PRICES_CSV)
    macro.round(4).to_csv(MACRO_CSV)
    meta = {
        "source": "Yahoo Finance via yfinance (adjusted close, daily)",
        "fetched_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "first_date": prices.index[0].strftime("%Y-%m-%d"),
        "last_date": prices.index[-1].strftime("%Y-%m-%d"),
        "rows": int(len(prices)),
        "tickers": list(TICKERS),
        "macro": [c.replace("^", "") for c in MACRO_TICKERS],
    }
    DATA_META_JSON.write_text(json.dumps(meta, indent=2))
    return meta


def load_prices() -> pd.DataFrame:
    """Daily adjusted prices, one column per ticker in ``TICKERS`` order."""
    df = pd.read_csv(PRICES_CSV, index_col="date", parse_dates=True)
    return df[list(TICKERS)]


def load_macro() -> pd.DataFrame:
    """Daily macro series: IRX and TNX (yields in percent) and VIX (index level)."""
    return pd.read_csv(MACRO_CSV, index_col="date", parse_dates=True)


def load_meta() -> dict:
    return json.loads(DATA_META_JSON.read_text())


def daily_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Simple daily returns; the first row (NaN) is dropped."""
    return prices.pct_change().dropna(how="all")


def daily_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return np.log(prices).diff().dropna(how="all")


def monthly_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Simple month-end to month-end returns."""
    month_end = prices.resample("ME").last()
    return month_end.pct_change().dropna(how="all")


def risk_free_daily(macro: pd.DataFrame) -> pd.Series:
    """Daily risk-free rate from the 13-week T-bill yield (percent, annualised)."""
    return (macro["IRX"].clip(lower=0) / 100.0) / TRADING_DAYS


def risk_free_annual_latest(macro: pd.DataFrame) -> float:
    return float(macro["IRX"].dropna().iloc[-1]) / 100.0


if __name__ == "__main__":  # python -m robo.data  -> refresh the snapshot
    print(json.dumps(refresh_snapshot(), indent=2))
