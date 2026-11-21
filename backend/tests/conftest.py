"""Shared pytest fixtures: the committed market-data snapshot, loaded once per session."""
from __future__ import annotations

import pandas as pd
import pytest

from robo.data import load_macro, load_prices, monthly_returns


@pytest.fixture(scope="session")
def prices() -> pd.DataFrame:
    """Daily adjusted prices for the 14-ETF universe."""
    return load_prices()


@pytest.fixture(scope="session")
def macro() -> pd.DataFrame:
    """Daily IRX, TNX and VIX series on the same dates as ``prices``."""
    return load_macro()


@pytest.fixture(scope="session")
def monthly_rets(prices: pd.DataFrame) -> pd.DataFrame:
    """Month-end to month-end simple returns for the 14-ETF universe."""
    return monthly_returns(prices)
