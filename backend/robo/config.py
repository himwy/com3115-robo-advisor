"""Project-wide constants: the investable universe, data paths and model settings.

Every other module imports from here so that the asset list, the date range and
the annualisation conventions are defined exactly once.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"
PRICES_CSV = DATA_DIR / "prices.csv"
MACRO_CSV = DATA_DIR / "macro.csv"
DATA_META_JSON = DATA_DIR / "meta.json"
FIGURES_DIR = ROOT / "docs" / "figures"

# Snapshot window. DBC (the youngest ETF in the universe) starts trading in
# February 2006, so March 2006 is the first month every asset has a full price.
START_DATE = "2006-03-01"

TRADING_DAYS = 252
MONTHS = 12
SEED = 42


@dataclass(frozen=True)
class Asset:
    ticker: str
    name: str
    asset_class: str
    description: str


# Fourteen liquid, long-history ETFs covering the main building blocks a retail
# robo-advisor would use. All are USD-denominated; for a Hong Kong investor the
# HKD-USD peg (7.75-7.85) keeps currency risk small, which is why a USD universe
# is a defensible simplification (discussed in docs/TECHNICAL_REPORT.md).
UNIVERSE: tuple[Asset, ...] = (
    Asset("SPY", "SPDR S&P 500", "Equity", "US large-cap equities"),
    Asset("IWM", "iShares Russell 2000", "Equity", "US small-cap equities"),
    Asset("EFA", "iShares MSCI EAFE", "Equity", "Developed markets ex-US equities"),
    Asset("EEM", "iShares MSCI Emerging Markets", "Equity", "Emerging-market equities"),
    Asset("EWH", "iShares MSCI Hong Kong", "Equity", "Hong Kong equities"),
    Asset("VNQ", "Vanguard Real Estate", "Real estate", "US listed real-estate investment trusts"),
    Asset("AGG", "iShares Core US Aggregate Bond", "Bonds", "US investment-grade bond market"),
    Asset("IEF", "iShares 7-10 Year Treasury", "Bonds", "Intermediate US government bonds"),
    Asset("TLT", "iShares 20+ Year Treasury", "Bonds", "Long-duration US government bonds"),
    Asset("LQD", "iShares iBoxx Investment Grade Corporate", "Bonds", "US investment-grade corporate bonds"),
    Asset("TIP", "iShares TIPS Bond", "Bonds", "US inflation-protected government bonds"),
    Asset("SHY", "iShares 1-3 Year Treasury", "Cash-like", "Short-term US government bonds, close to cash"),
    Asset("GLD", "SPDR Gold Shares", "Commodities", "Physical gold"),
    Asset("DBC", "Invesco DB Commodity Index", "Commodities", "Broad commodity futures basket"),
)
TICKERS: tuple[str, ...] = tuple(a.ticker for a in UNIVERSE)
ASSET_BY_TICKER = {a.ticker: a for a in UNIVERSE}

# Market-wide series used as model features and for the risk-free rate.
#   ^IRX : 13-week US Treasury bill yield, in percent  -> risk-free rate
#   ^TNX : 10-year US Treasury yield, in percent       -> term spread feature
#   ^VIX : CBOE implied volatility index               -> fear-gauge feature
MACRO_TICKERS: tuple[str, ...] = ("^IRX", "^TNX", "^VIX")

# Portfolio construction defaults.
MAX_WEIGHT = 0.35          # no single ETF above 35% (concentration limit)
TRANSACTION_COST_BPS = 10  # one-way cost per unit of turnover in the backtest

# Black-Litterman settings.
# Reference ("market") portfolio used to back out equilibrium returns. It is a
# global multi-asset proxy: about 51% equities and REITs, 38% bonds, 6% cash-like
# and 5% commodities, close to the world's investable-wealth split.
REFERENCE_WEIGHTS: dict[str, float] = {
    "SPY": 0.25, "IWM": 0.04, "EFA": 0.12, "EEM": 0.05, "EWH": 0.02, "VNQ": 0.03,
    "AGG": 0.15, "IEF": 0.08, "TLT": 0.04, "LQD": 0.07, "TIP": 0.04,
    "SHY": 0.06, "GLD": 0.03, "DBC": 0.02,
}
RISK_AVERSION = 2.5        # delta in pi = delta * Sigma * w_ref (He and Litterman, 1999)
BL_TAU = 0.05              # uncertainty in the prior, as a fraction of Sigma
VIEW_CONFIDENCE = 0.25     # Idzorek-style confidence in the ML return views (0 = ignore views)

# Estimation windows.
COV_LOOKBACK_DAYS = 756        # three years of daily returns for correlations
SAMPLE_MEAN_LOOKBACK_MONTHS = 60
MIN_TRAIN_MONTHS = 60          # ML models need five years before the first forecast
RETRAIN_EVERY_MONTHS = 12      # walk-forward: refit the ML models once a year
BACKTEST_START = "2012-03-31"  # first rebalance date = first out-of-sample ML forecast (252-day feature warm-up + MIN_TRAIN_MONTHS)

# Monte Carlo projection shown on the portfolio page.
PROJECTION_YEARS = 10
PROJECTION_PATHS = 5000

# Portfolio construction v2 (see SPEC.md "construction.py").
REBALANCE_BAND = 0.05      # trade only when an asset is >5 percentage points off target
OVERLAY_ASSET = "SHY"      # cash-like ETF that absorbs the risk overlay's de-risking

MODEL_VERSION = "3.0.0"
