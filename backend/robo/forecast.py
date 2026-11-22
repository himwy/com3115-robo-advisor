"""Machine-learning forecasts of volatility and returns, with a walk-forward evaluation.

Why forecast at all?  A portfolio optimiser needs two inputs: how risky each asset
will be (the covariance matrix) and how much it will earn (expected returns).
Both are unknown, and the usual shortcut, "the next month looks like the last
few years", is slow to notice a change in market conditions.  This module turns
both inputs into supervised-learning problems on a monthly panel with one row
per month-end and ETF.

Volatility is highly predictable.  It clusters (calm months follow calm months,
turbulent follow turbulent) and it mean-reverts, so past realised volatility
and the VIX carry a lot of information.  Returns are almost unpredictable, in
line with the efficient-market view, so the return models are judged against
a deliberately hard baseline (the historical mean) and are expected to add
little.  Reporting that honestly is part of the result.

Design rules that keep the evaluation honest
    * One feature function (``_feature_rows``) feeds both the training panel and
      the live forecast, so there is no train/serve skew.  Every feature at date
      t is a rolling or exponentially weighted statistic of data up to and
      including t.
    * Targets look one calendar month ahead.  Rows whose target month has not
      finished are dropped from the panel.
    * Walk-forward: the models are refitted once a year on an expanding window.
      A prediction for month-end T only ever uses rows with t < T, whose
      targets were fully realised by T.
    * Model choice follows a rule written down before the results were seen:
      lowest QLIKE for volatility, highest rank IC for returns.

Dates in the panel are calendar month-end labels (the same labels as
``data.monthly_returns``).  The features behind a label use every trading day up
to and including that month-end.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import (
    ASSET_BY_TICKER,
    CACHE_DIR,
    MIN_TRAIN_MONTHS,
    MONTHS,
    RETRAIN_EVERY_MONTHS,
    SEED,
    TICKERS,
    TRADING_DAYS,
    UNIVERSE,
    VIEW_CONFIDENCE,
)
from .data import daily_log_returns, load_macro, load_prices, risk_free_daily

log = logging.getLogger(__name__)

EWMA_LAMBDA = 0.94                       # RiskMetrics decay for daily returns
VOL_WINDOWS = (5, 21, 63, 252)           # trading days: 1 week, 1 month, 3 months, 1 year
_VOL_FLOOR = 1e-4                        # keeps log(vol) finite for a perfectly flat price series
_IMPORTANCE_BLOCKS = 3                   # last walk-forward blocks used for permutation importance
_IMPORTANCE_REPEATS = 10
_DM_LAGS = 3                             # Newey-West lags for the Diebold-Mariano test
_ANN = np.sqrt(TRADING_DAYS)

ASSET_CLASSES: tuple[str, ...] = tuple(dict.fromkeys(a.asset_class for a in UNIVERSE))
CLASS_COLUMNS: tuple[str, ...] = tuple(f"cls_{c}" for c in ASSET_CLASSES)

VOL_FEATURES: list[str] = [
    "lrv_5", "lrv_21", "lrv_63", "lrv_252", "log_semivol_21",
    "ret_1m", "abs_ret_1m", "log_vix", "vix_chg_1m", *CLASS_COLUMNS,
]
HAR_FEATURES: list[str] = ["lrv_5", "lrv_21", "lrv_63"]
RETURN_FEATURES: list[str] = [
    "ret_1m", "ret_3m", "ret_6m", "ret_12_1", "lrv_21", "lrv_63",
    "log_vix", "term_spread", "drawdown_12m", *CLASS_COLUMNS,
]
FEATURE_COLUMNS: list[str] = sorted(
    {*VOL_FEATURES, *RETURN_FEATURES, "ewma_vol"}, key=lambda c: (c.startswith("cls_"), c)
)
TARGET_COLUMNS: list[str] = ["rv_next", "ret_next"]

FEATURE_LABELS = {
    "lrv_5": "Realised vol, 1 week",
    "lrv_21": "Realised vol, 1 month",
    "lrv_63": "Realised vol, 3 months",
    "lrv_252": "Realised vol, 1 year",
    "log_semivol_21": "Downside semi-vol, 1 month",
    "ret_1m": "Return, 1 month",
    "abs_ret_1m": "Absolute return, 1 month",
    "log_vix": "VIX level",
    "vix_chg_1m": "VIX change, 1 month",
    "asset_class": "Asset class",
}

Predictor = Callable[[pd.DataFrame], np.ndarray]
Fitter = Callable[[pd.DataFrame], Predictor]


# ----------------------------------------------------------------------------
# Feature engineering
# ----------------------------------------------------------------------------

def _log_vol(vol: pd.DataFrame) -> pd.DataFrame:
    """Natural log of a volatility estimate, floored so a flat series cannot give -inf."""
    return np.log(vol.clip(lower=_VOL_FLOOR))


def _broadcast(series: pd.Series, columns: pd.Index) -> pd.DataFrame:
    """Repeat a market-wide series (VIX, yields) as one identical column per ticker."""
    values = np.tile(series.to_numpy()[:, None], (1, len(columns)))
    return pd.DataFrame(values, index=series.index, columns=columns)


def _wide_features(prices: pd.DataFrame, macro: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Every feature as a (date x ticker) table of daily values.

    All statistics are trailing: rolling windows and an exponentially weighted
    average look backwards only, so the value on day t cannot see day t+1.

    * Realised volatility over 1 week to 1 year is the standard deviation of
      daily log returns, annualised and logged.  Using several horizons lets a
      model separate a one-off spike from a persistent change of regime.
    * Downside semi-volatility counts only falling days, because investors
      fear losses more than gains.
    * The EWMA estimate is the RiskMetrics benchmark: yesterday's variance is
      blended with today's squared return, 94% / 6%.
    * Momentum is the return over the past 1, 3, 6 months and 12-1 months (the
      last year excluding the most recent month, as in Jegadeesh-Titman).
    * VIX, its one-month change and the 10y-3m yield spread describe the market
      environment shared by all assets.
    """
    columns = prices.columns
    log_ret = np.log(prices).diff()
    macro = macro.reindex(prices.index).ffill()
    log_vix = np.log(macro["VIX"])

    feats: dict[str, pd.DataFrame] = {}
    for window in VOL_WINDOWS:
        feats[f"lrv_{window}"] = _log_vol(log_ret.rolling(window).std() * _ANN)
    downside = log_ret.clip(upper=0.0) ** 2
    feats["log_semivol_21"] = _log_vol(np.sqrt(downside.rolling(21).mean() * TRADING_DAYS))
    ewma_var = (log_ret ** 2).ewm(alpha=1 - EWMA_LAMBDA, adjust=False).mean()
    feats["ewma_vol"] = np.sqrt(ewma_var * TRADING_DAYS)

    for name, lag in (("ret_1m", 21), ("ret_3m", 63), ("ret_6m", 126)):
        feats[name] = prices / prices.shift(lag) - 1.0
    feats["abs_ret_1m"] = feats["ret_1m"].abs()
    feats["ret_12_1"] = prices.shift(21) / prices.shift(TRADING_DAYS) - 1.0
    feats["drawdown_12m"] = prices / prices.rolling(TRADING_DAYS).max() - 1.0

    feats["log_vix"] = _broadcast(log_vix, columns)
    feats["vix_chg_1m"] = _broadcast(log_vix.diff(21), columns)
    feats["term_spread"] = _broadcast(macro["TNX"] - macro["IRX"], columns)

    for asset_class, column in zip(ASSET_CLASSES, CLASS_COLUMNS):
        flags = {t: float(ASSET_BY_TICKER[t].asset_class == asset_class) for t in columns}
        feats[column] = pd.DataFrame(flags, index=prices.index)
    return feats


def _to_long(wide: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Stack named (date x ticker) tables into one frame indexed by (date, ticker)."""
    frame = pd.concat(wide, axis=1, names=["feature", "ticker"]).stack("ticker")
    frame.index.names = ["date", "ticker"]
    return frame.sort_index()


def _feature_rows(prices: pd.DataFrame, macro: pd.DataFrame,
                  dates: pd.DatetimeIndex, labels: pd.DatetimeIndex) -> pd.DataFrame:
    """Feature rows on the trading days ``dates``, relabelled with ``labels``.

    This is the single feature code path used by the training panel and by live
    forecasts.  ``dates`` must be trading days present in ``prices``.
    """
    wide = _wide_features(prices, macro)
    picked = {}
    for name, table in wide.items():
        rows = table.loc[dates]
        rows.index = labels
        picked[name] = rows
    return _to_long(picked)[FEATURE_COLUMNS]


def _month_labels(index: pd.DatetimeIndex) -> pd.PeriodIndex:
    """Calendar month (year and month) of each date, used to group daily data into months."""
    return index.to_period("M")


def _last_trading_days(index: pd.DatetimeIndex) -> pd.Series:
    """Last trading day of each calendar month, indexed by the calendar month-end label."""
    last = index.to_series().groupby(_month_labels(index)).max()
    return pd.Series(last.to_numpy(), index=last.index.end_time.normalize())


def _month_closed(month_ends: pd.DatetimeIndex, asof: pd.Timestamp) -> np.ndarray:
    """True where the month ending at the calendar label has finished by ``asof``.

    A month counts as finished once ``asof`` reaches its last weekday (or any
    later month).  Using weekdays rather than the exchange calendar errs on the
    safe side around holidays: a target window is never treated as complete too
    early.  Panel construction and model fitting share this rule, so data cut at
    a month-end gives exactly the same training rows as the full data set.
    """
    overshoot = np.maximum(month_ends.day_of_week - 4, 0)
    last_weekday = month_ends - pd.to_timedelta(overshoot, unit="D")
    return np.asarray(asof >= last_weekday)


def _monthly_targets(prices: pd.DataFrame, macro: pd.DataFrame) -> pd.DataFrame:
    """Realised next-month volatility and excess return, labelled by the month before.

    * ``rv_next``: standard deviation of the daily log returns inside the next
      calendar month, annualised with sqrt(252).
    * ``ret_next``: that month's simple return minus the T-bill return earned
      over the same days (the daily 13-week yield compounded).  Excess return is
      what a risky asset earns for taking risk, which is what Black-Litterman
      views are about.

    Months that are not finished at the end of the data get no target.
    """
    log_ret = daily_log_returns(prices)
    period = _month_labels(log_ret.index)
    rv = log_ret.groupby(period).std() * _ANN
    ret = np.expm1(log_ret.groupby(period).sum())
    rf_log = np.log1p(risk_free_daily(macro).reindex(log_ret.index))
    rf = np.expm1(rf_log.groupby(period).sum())

    month_ends = pd.DatetimeIndex(rv.index.end_time.normalize())
    closed = pd.Series(_month_closed(month_ends, prices.index[-1]), index=rv.index)
    next_closed = closed.shift(-1, fill_value=False)
    wide = {
        "rv_next": rv.shift(-1).where(next_closed, axis=0),
        "ret_next": ret.sub(rf, axis=0).shift(-1).where(next_closed, axis=0),
    }
    for table in wide.values():
        table.index = month_ends
    return _to_long(wide)[TARGET_COLUMNS]


def build_panel(prices: pd.DataFrame, macro: pd.DataFrame) -> pd.DataFrame:
    """Monthly modelling panel indexed by (month-end, ticker).

    Columns are the features (see ``FEATURE_COLUMNS``) plus the two targets
    ``rv_next`` and ``ret_next``.  Rows before the 252-day warm-up and rows whose
    target month is not yet finished are dropped, so the result has no missing
    values and can be passed straight to the models.
    """
    trading_days = _last_trading_days(prices.index)
    features = _feature_rows(prices, macro, pd.DatetimeIndex(trading_days.to_numpy()),
                             pd.DatetimeIndex(trading_days.index))
    targets = _monthly_targets(prices, macro)
    return features.join(targets, how="inner").dropna()


def features_asof(prices: pd.DataFrame, macro: pd.DataFrame, asof: pd.Timestamp) -> pd.DataFrame:
    """One feature row per ticker using only data up to ``asof`` (index: ticker, config order).

    ``asof`` may be any date, including a day in the middle of a month, so the
    latest market state can be scored.  It runs the same code as ``build_panel``.
    """
    prices, macro = prices.loc[:pd.Timestamp(asof)], macro.loc[:pd.Timestamp(asof)]
    if prices.empty:
        raise ValueError(f"No price data on or before {asof}")
    last = prices.index[-1:]
    rows = _feature_rows(prices, macro, last, last).droplevel("date").reindex(list(TICKERS))
    if rows.isna().any().any():
        raise ValueError(f"Not enough history before {last[0].date()}: features need {TRADING_DAYS + 1} trading days")
    return rows


# ----------------------------------------------------------------------------
# Candidate models
# ----------------------------------------------------------------------------

@dataclass(frozen=True)
class Candidate:
    """A forecasting method: a key, a display label and a function that fits it."""

    key: str
    label: str
    fit: Fitter


def _tickers_of(x: pd.DataFrame) -> pd.Index:
    """Ticker of each row, for both the (date, ticker) panel and a ticker-indexed feature table."""
    return x.index.get_level_values("ticker")


def _naive_vol(_: pd.DataFrame) -> Predictor:
    """Next month looks like the last one: forecast = realised vol over the last 21 trading days."""
    return lambda x: np.exp(x["lrv_21"].to_numpy())


def _ewma_vol(_: pd.DataFrame) -> Predictor:
    """RiskMetrics: an exponentially weighted average that reacts quickly to shocks."""
    return lambda x: x["ewma_vol"].to_numpy()


def _regression_vol(make_estimator: Callable[[], object], features: list[str]) -> Fitter:
    """Fit a regression on log(rv_next); forecasts are mapped back with exp.

    Modelling the log keeps forecasts positive, tames the right-skew of
    volatility and makes errors proportional (a 2-point miss matters more for a
    bond fund than for emerging-market equities).
    """
    def fit(train: pd.DataFrame) -> Predictor:
        model = make_estimator()
        model.fit(train[features], np.log(train["rv_next"].clip(lower=_VOL_FLOOR)))
        return lambda x: np.exp(model.predict(x[features]))
    return fit


def _hist_mean(train: pd.DataFrame) -> Predictor:
    """Baseline: each asset's average past excess return (expanding window)."""
    means = train.groupby(level="ticker")["ret_next"].mean()
    return lambda x: means.reindex(_tickers_of(x)).to_numpy()


def _monthly_vol_scale(x: pd.DataFrame) -> np.ndarray:
    """One month's typical move for each row: the EWMA volatility divided by sqrt(12)."""
    return np.maximum(x["ewma_vol"].to_numpy() / np.sqrt(MONTHS), _VOL_FLOOR)


def _regression_return(make_estimator: Callable[[], object]) -> Fitter:
    """Fit a regression of next-month excess return on the return features.

    The target is the excess return divided by the asset's current monthly
    volatility, i.e. a return measured in "units of risk".  Without this a
    pooled model is dominated by the wildest assets (a 20% month in emerging
    markets) and ignores the calm ones (a 0.2% month in short-term Treasuries);
    in risk units every asset speaks with a comparable voice.  Forecasts are
    multiplied back by the same volatility to give a return.
    """
    def fit(train: pd.DataFrame) -> Predictor:
        model = make_estimator()
        model.fit(train[RETURN_FEATURES], train["ret_next"].to_numpy() / _monthly_vol_scale(train))
        return lambda x: model.predict(x[RETURN_FEATURES]) * _monthly_vol_scale(x)
    return fit


def _ridge(alpha: float) -> Callable[[], object]:
    """Standardised ridge regression: linear, with shrinkage against overfitting."""
    return lambda: make_pipeline(StandardScaler(), Ridge(alpha=alpha))


def _forest() -> RandomForestRegressor:
    """Random forest: averages many shallow, decorrelated trees; captures non-linear effects."""
    return RandomForestRegressor(n_estimators=300, max_depth=8, min_samples_leaf=15,
                                 max_features=0.5, n_jobs=-1, random_state=SEED)


def _boosted_trees(max_depth: int, learning_rate: float, max_iter: int,
                   min_samples_leaf: int, l2: float) -> Callable[[], object]:
    """Gradient-boosted trees: small trees added one by one, each fixing earlier errors."""
    return lambda: HistGradientBoostingRegressor(
        max_depth=max_depth, learning_rate=learning_rate, max_iter=max_iter,
        min_samples_leaf=min_samples_leaf, l2_regularization=l2,
        early_stopping=False, random_state=SEED)


VOL_CANDIDATES: dict[str, Candidate] = {c.key: c for c in (
    Candidate("naive", "Last month (naive)", _naive_vol),
    Candidate("ewma", "EWMA (RiskMetrics 0.94)", _ewma_vol),
    Candidate("har", "HAR (OLS on 1w, 1m, 3m vol)", _regression_vol(LinearRegression, HAR_FEATURES)),
    Candidate("ridge", "Ridge regression", _regression_vol(_ridge(10.0), VOL_FEATURES)),
    Candidate("random_forest", "Random forest", _regression_vol(_forest, VOL_FEATURES)),
    Candidate("hgb", "Gradient boosting (HGB)",
              _regression_vol(_boosted_trees(3, 0.05, 200, 30, 1.0), VOL_FEATURES)),
)}
RET_CANDIDATES: dict[str, Candidate] = {c.key: c for c in (
    Candidate("hist_mean", "Historical mean", _hist_mean),
    Candidate("ridge", "Ridge regression", _regression_return(_ridge(300.0))),
    Candidate("hgb", "Gradient boosting (HGB)",
              _regression_return(_boosted_trees(2, 0.03, 100, 80, 10.0))),
)}


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------

def qlike_loss(actual: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Per-observation QLIKE loss: ratio - log(ratio) - 1 with ratio = actual / forecast.

    QLIKE is zero for a perfect forecast and grows faster when the forecast is
    too low than too high, which matches the cost of underestimating risk.  It
    is the loss Patton (2011) shows ranks volatility forecasts consistently
    even when the realised volatility is itself a noisy measurement.
    """
    ratio = np.maximum(np.asarray(actual, dtype=float), _VOL_FLOOR) / np.asarray(pred, dtype=float)
    return ratio - np.log(ratio) - 1.0


def _r2(actual: np.ndarray, pred: np.ndarray) -> float:
    """Out-of-sample R^2: 1 - squared error / variance of the actual values."""
    actual, pred = np.asarray(actual, dtype=float), np.asarray(pred, dtype=float)
    return float(1.0 - np.sum((actual - pred) ** 2) / np.sum((actual - actual.mean()) ** 2))


def volatility_metrics(actual: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    """RMSE, MAE, R^2 and QLIKE of a volatility forecast, all on the volatility scale."""
    err = np.asarray(actual, dtype=float) - np.asarray(pred, dtype=float)
    return {
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(np.abs(err))),
        "r2": _r2(actual, pred),
        "qlike": float(np.mean(qlike_loss(actual, pred))),
    }


def _newey_west_t(x: np.ndarray, lags: int) -> float:
    """t-statistic of the mean of a serially correlated series (Bartlett kernel)."""
    x = np.asarray(x, dtype=float)
    n, centred = len(x), x - x.mean()
    variance = centred @ centred / n
    for lag in range(1, lags + 1):
        weight = 1.0 - lag / (lags + 1)
        variance += 2.0 * weight * (centred[lag:] @ centred[:-lag]) / n
    return float(x.mean() / np.sqrt(variance / n))


def _diebold_mariano(oos: pd.DataFrame, key: str) -> float:
    """Diebold-Mariano t-stat that model ``key`` has lower QLIKE than the naive forecast.

    Losses are averaged across assets within each month (assets move together,
    so pooling them as independent draws would overstate the evidence).  A
    positive value means the model beats the naive forecast.
    """
    actual = oos["rv_next"].to_numpy()
    gain = qlike_loss(actual, oos["vol_naive"].to_numpy()) - qlike_loss(actual, oos[f"vol_{key}"].to_numpy())
    monthly = pd.Series(gain, index=oos.index).groupby(level="date").mean()
    return _newey_west_t(monthly.to_numpy(), _DM_LAGS)


def _monthly_ic(oos: pd.DataFrame, key: str) -> pd.Series:
    """Spearman rank correlation between forecast and outcome across assets, per month.

    The information coefficient (IC) asks the question a portfolio manager cares
    about: does the model rank the assets in the right order?  A month in which
    the model gives every asset the same forecast carries no ranking information
    and scores zero.
    """
    def one_month(group: pd.DataFrame) -> float:
        if group[f"ret_{key}"].nunique() < 2:
            return 0.0
        return float(stats.spearmanr(group[f"ret_{key}"], group["ret_next"])[0])
    return oos.groupby(level="date")[[f"ret_{key}", "ret_next"]].apply(one_month)


def return_metrics(oos: pd.DataFrame, key: str) -> dict[str, float]:
    """Out-of-sample R^2 vs the historical mean, rank IC (with t-stat) and sign hit rate.

    The R^2 is the Campbell-Thompson (2008) statistic: it is positive only if the
    model beats the historical-mean forecast, a bar that most return predictors
    fail to clear.
    """
    actual, pred, base = oos["ret_next"].to_numpy(), oos[f"ret_{key}"].to_numpy(), oos["ret_hist_mean"].to_numpy()
    ic = _monthly_ic(oos, key)
    return {
        "r2_oos": float(1.0 - np.sum((actual - pred) ** 2) / np.sum((actual - base) ** 2)),
        "ic_mean": float(ic.mean()),
        "ic_tstat": float(ic.mean() / (ic.std(ddof=1) / np.sqrt(len(ic)))),
        "hit_rate": float(np.mean(np.sign(pred) == np.sign(actual))),
    }


def select_models(vol_models: list[dict], ret_models: list[dict]) -> dict[str, str]:
    """Apply the pre-registered selection rule to two lists of metric rows.

    Volatility: lowest QLIKE.  Returns: highest mean rank IC.  The rule was fixed
    before any result was seen, so the choice is not a search over metrics.
    """
    return {
        "vol": min(vol_models, key=lambda m: m["qlike"])["key"],
        "ret": max(ret_models, key=lambda m: m["ic_mean"])["key"],
    }


# ----------------------------------------------------------------------------
# Walk-forward engine
# ----------------------------------------------------------------------------

def _blocks(n_months: int, min_train: int, retrain_every: int) -> list[tuple[int, int]]:
    """(first, last) month positions of each test block; models refit at every block start."""
    if n_months <= min_train:
        raise ValueError(f"Panel has {n_months} months; need more than {min_train} to evaluate")
    return [(start, min(start + retrain_every, n_months) - 1)
            for start in range(min_train, n_months, retrain_every)]


def _split(panel: pd.DataFrame, months: pd.DatetimeIndex,
           block: tuple[int, int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Training rows strictly before the block, and the block's test rows."""
    date = panel.index.get_level_values("date")
    first, last = block
    train = panel[date < months[first]]
    test = panel[(date >= months[first]) & (date <= months[last])]
    return train, test


def _predict_block(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Fit every candidate on ``train`` and predict ``test``; also carry the realised targets."""
    out = pd.DataFrame(index=test.index)
    for key, candidate in VOL_CANDIDATES.items():
        out[f"vol_{key}"] = candidate.fit(train)(test)
    for key, candidate in RET_CANDIDATES.items():
        out[f"ret_{key}"] = candidate.fit(train)(test)
    out[TARGET_COLUMNS] = test[TARGET_COLUMNS]
    return out


def _metric_tables(oos: pd.DataFrame) -> tuple[list[dict], list[dict]]:
    """Metric rows (as in model_eval.json) for every volatility and return candidate."""
    actual = oos["rv_next"].to_numpy()
    vol_rows = []
    for key, cand in VOL_CANDIDATES.items():
        row = {"key": key, "label": cand.label, **volatility_metrics(actual, oos[f"vol_{key}"].to_numpy())}
        row["dm_t_vs_naive"] = None if key == "naive" else _diebold_mariano(oos, key)
        vol_rows.append(row)
    ret_rows = [{"key": key, "label": cand.label, **return_metrics(oos, key)}
                for key, cand in RET_CANDIDATES.items()]
    return vol_rows, ret_rows


@dataclass(frozen=True)
class WalkForwardResult:
    """Out-of-sample predictions of every candidate and the metrics that rank them."""

    oos: pd.DataFrame
    vol_rows: list[dict]
    ret_rows: list[dict]

    @property
    def selected(self) -> dict[str, str]:
        return select_models(self.vol_rows, self.ret_rows)


_WALK_FORWARD_CACHE: dict[tuple, WalkForwardResult] = {}


def _walk_forward(panel: pd.DataFrame, min_train: int, retrain_every: int) -> WalkForwardResult:
    """Run the expanding-window walk-forward once per distinct panel.

    The walk-forward is the slowest step, and the evaluation, the backtest and the
    live forecast all need it.  Results are cached on a content hash of the panel
    (which changes whenever the data's last date or any value changes).
    """
    key = (int(pd.util.hash_pandas_object(panel, index=True).sum()), len(panel), min_train, retrain_every)
    if key not in _WALK_FORWARD_CACHE:
        months = panel.index.get_level_values("date").unique().sort_values()
        started = time.perf_counter()
        blocks = [_predict_block(*_split(panel, months, b)) for b in _blocks(len(months), min_train, retrain_every)]
        log.info("walk-forward over %d months took %.1fs", len(months), time.perf_counter() - started)
        oos = pd.concat(blocks)
        if len(_WALK_FORWARD_CACHE) >= 4:
            _WALK_FORWARD_CACHE.clear()
        _WALK_FORWARD_CACHE[key] = WalkForwardResult(oos, *_metric_tables(oos))
    return _WALK_FORWARD_CACHE[key]


def walk_forward_candidates(panel: pd.DataFrame, *, min_train_months: int = MIN_TRAIN_MONTHS,
                            retrain_every_months: int = RETRAIN_EVERY_MONTHS) -> pd.DataFrame:
    """Strictly out-of-sample forecasts of every candidate model, indexed by (date, ticker).

    ``walk_forward_predictions`` returns only the selected models.  This returns
    all of them, for comparing candidates (the evaluation notebook, the tests):
    columns ``vol_<key>`` (annualised volatility) for every volatility candidate,
    ``ret_<key>`` (monthly excess return) for every return candidate, and the
    realised targets ``rv_next`` and ``ret_next``.  It reads the same cached
    walk-forward as the other functions, so the numbers are identical to
    theirs; the caller gets a copy.
    """
    return _walk_forward(panel, min_train_months, retrain_every_months).oos.copy()


def walk_forward_predictions(panel: pd.DataFrame, *, min_train_months: int = MIN_TRAIN_MONTHS,
                             retrain_every_months: int = RETRAIN_EVERY_MONTHS) -> pd.DataFrame:
    """Strictly out-of-sample forecasts from the selected models, indexed by (date, ticker).

    Columns: ``vol_pred`` (annualised volatility) and ``ret_pred`` (expected
    monthly excess return).  The forecast at month-end T comes from models fitted
    only on rows with t < T.  The backtest reads these, so the backtest and the
    model evaluation use identical predictions.

    The model *choice* uses the whole evaluation period (as the written rule
    says), which is a mild form of selection bias with only six and three
    candidates; the forecasts themselves never use future data.  Use
    ``walk_forward_predictions_nested`` when even the choice must be free of it.
    """
    result = _walk_forward(panel, min_train_months, retrain_every_months)
    chosen, oos = result.selected, result.oos
    return pd.DataFrame({"vol_pred": oos[f"vol_{chosen['vol']}"], "ret_pred": oos[f"ret_{chosen['ret']}"]})


# ----------------------------------------------------------------------------
# Nested model selection (no look-ahead in the choice of model)
# ----------------------------------------------------------------------------

NESTED_MIN_HISTORY_MONTHS = 24
# Used until enough out-of-sample history exists.  Both are chosen on theory, not
# on results: HAR is the standard econometric benchmark for realised volatility,
# and the historical mean is the conservative baseline for expected returns.
NESTED_DEFAULT_MODELS: dict[str, str] = {"vol": "har", "ret": "hist_mean"}


@dataclass(frozen=True)
class NestedPredictions:
    """Out-of-sample forecasts plus the model chosen at every annual refit.

    ``predictions`` has the layout of ``walk_forward_predictions``.  ``selection``
    lists ``{"from": "YYYY-MM-DD", "vol": key, "ret": key}``, one entry per refit,
    where ``from`` is the month-end label at which that choice starts to apply.
    ``skill`` holds, for every month-end label in ``predictions``, the mean rank
    IC of the return model in force at that label, measured on its out-of-sample
    forecasts dated strictly before the label (see ``known_ic``).  It is the
    demonstrated forecasting skill that sizes the return views of the backtest.
    """

    predictions: pd.DataFrame
    selection: list[dict]
    skill: pd.Series


def _history_scores(oos: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Month-by-month accuracy of every candidate (rows: month, columns: model key).

    Returns the QLIKE loss of each volatility candidate (averaged over assets) and
    the rank IC of each return candidate.  They are computed once and then sliced
    by date, so the choice at a refit only ever sees months before it.
    """
    actual = oos["rv_next"].to_numpy()
    qlike = pd.DataFrame({key: qlike_loss(actual, oos[f"vol_{key}"].to_numpy()) for key in VOL_CANDIDATES},
                         index=oos.index).groupby(level="date").mean()
    ic = pd.DataFrame({key: _monthly_ic(oos, key) for key in RET_CANDIDATES})
    return qlike, ic


def _nested_choice(qlike: pd.DataFrame, ic: pd.DataFrame, refit: pd.Timestamp,
                   min_history: int) -> dict[str, str]:
    """The models to use from month-end ``refit``, judged on months strictly before it.

    The target of the month labelled t is the following month, so every month
    before ``refit`` has a fully realised outcome by the refit date.  With fewer
    than ``min_history`` such months a ranking would be mostly noise, so the
    theory-based defaults apply instead.  Otherwise the same rule as
    ``select_models`` is used: lowest QLIKE for volatility, highest IC for returns.
    """
    seen_qlike, seen_ic = qlike[qlike.index < refit], ic[ic.index < refit]
    if len(seen_qlike) < min_history:
        return dict(NESTED_DEFAULT_MODELS)
    return select_models(
        [{"key": key, "qlike": float(value)} for key, value in seen_qlike.mean().items()],
        [{"key": key, "ic_mean": float(value)} for key, value in seen_ic.mean().items()],
    )


def known_ic(monthly_ic: pd.Series, min_history: int = NESTED_MIN_HISTORY_MONTHS) -> pd.Series:
    """The IC track record a forecaster has at each month-end: the mean IC of the months before it.

    ``monthly_ic`` is one model's rank IC per month-end label, in date order.  The
    result at label t averages the months strictly before t, whose outcomes had all
    been realised by t, so it can be used to size a decision made at t without
    look-ahead.  Until ``min_history`` such months exist the track record is too
    short to mean anything and the result is 0, which switches the views off.
    """
    seen = monthly_ic.expanding()
    return seen.mean().shift(1).where(seen.count().shift(1) >= min_history, 0.0)


def walk_forward_predictions_nested(panel: pd.DataFrame, *, min_train_months: int = MIN_TRAIN_MONTHS,
                                    retrain_every_months: int = RETRAIN_EVERY_MONTHS,
                                    min_history_months: int = NESTED_MIN_HISTORY_MONTHS) -> NestedPredictions:
    """Out-of-sample forecasts where the model *choice* is also out of sample.

    ``walk_forward_predictions`` picks the best model using results from the whole
    evaluation period, so a backtest built on it quietly uses the future to choose
    its forecaster.  Here the choice is made again at every annual refit date T,
    using only the out-of-sample predictions dated before T (their outcomes were
    known by T).  Until ``min_history_months`` of such history exist the
    theory-based defaults (HAR volatility, historical-mean returns) are used.
    This is nested model selection: an outer walk-forward over the choice of model
    wrapped around the inner walk-forward that fits it.  The IC track record of the
    model in force at each month-end is returned alongside (``skill``).
    """
    oos = _walk_forward(panel, min_train_months, retrain_every_months).oos
    months = panel.index.get_level_values("date").unique().sort_values()
    qlike, ic = _history_scores(oos)
    dates = oos.index.get_level_values("date")
    pieces, selection, skill = [], [], []
    for first, last in _blocks(len(months), min_train_months, retrain_every_months):
        refit = months[first]
        chosen = _nested_choice(qlike, ic, refit, min_history_months)
        block = oos[(dates >= refit) & (dates <= months[last])]
        pieces.append(pd.DataFrame({"vol_pred": block[f"vol_{chosen['vol']}"],
                                    "ret_pred": block[f"ret_{chosen['ret']}"]}))
        skill.append(known_ic(ic[chosen["ret"]], min_history_months).loc[block.index.get_level_values("date").unique()])
        selection.append({"from": refit.strftime("%Y-%m-%d"), **chosen})
    return NestedPredictions(pd.concat(pieces), selection, pd.concat(skill).rename("ic"))


# ----------------------------------------------------------------------------
# Evaluation report
# ----------------------------------------------------------------------------

def _permutation_importance(panel: pd.DataFrame, key: str, min_train: int,
                            retrain_every: int) -> list[dict]:
    """Loss in accuracy when one input is shuffled, for the selected volatility model.

    For each of the last few walk-forward blocks the model is refitted on its
    own training window, then one feature at a time is shuffled across the
    block's test rows.  If QLIKE rises a lot the model leaned on that feature.
    The one-hot asset-class columns are shuffled together as one feature.
    Inputs that carry overlapping information (the volatility windows) share
    credit, so each score understates how much that information matters.
    """
    months = panel.index.get_level_values("date").unique().sort_values()
    groups = {FEATURE_LABELS[f]: [f] for f in VOL_FEATURES if f not in CLASS_COLUMNS}
    groups[FEATURE_LABELS["asset_class"]] = list(CLASS_COLUMNS)
    rng = np.random.default_rng(SEED)
    totals, n_rows = dict.fromkeys(groups, 0.0), 0
    for block in _blocks(len(months), min_train, retrain_every)[-_IMPORTANCE_BLOCKS:]:
        train, test = _split(panel, months, block)
        predict, actual = VOL_CANDIDATES[key].fit(train), test["rv_next"].to_numpy()
        base = float(np.mean(qlike_loss(actual, predict(test))))
        for name, columns in groups.items():
            losses = []
            for _ in range(_IMPORTANCE_REPEATS):
                shuffled = test.copy()
                shuffled[columns] = test[columns].to_numpy()[rng.permutation(len(test))]
                losses.append(float(np.mean(qlike_loss(actual, predict(shuffled)))))
            totals[name] += (np.mean(losses) - base) * len(test)
        n_rows += len(test)
    ranked = sorted(((name, total / n_rows) for name, total in totals.items()), key=lambda kv: -kv[1])
    return [{"feature": name, "importance": value} for name, value in ranked]


def _by_asset(oos: pd.DataFrame, key: str) -> list[dict]:
    """Within-asset R^2 of the selected and the naive volatility forecast."""
    rows = []
    for ticker in TICKERS:
        part = oos.xs(ticker, level="ticker")
        rows.append({"ticker": ticker,
                     "r2_selected": _r2(part["rv_next"], part[f"vol_{key}"]),
                     "r2_naive": _r2(part["rv_next"], part["vol_naive"])})
    return rows


def _sample_path(oos: pd.DataFrame, key: str, ticker: str = "SPY") -> dict:
    """Actual versus predicted versus naive volatility for one ticker, for the chart."""
    part = oos.xs(ticker, level="ticker")
    return {"ticker": ticker,
            "dates": [d.strftime("%Y-%m-%d") for d in part.index],
            "actual": part["rv_next"].tolist(),
            "predicted": part[f"vol_{key}"].tolist(),
            "naive": part["vol_naive"].tolist()}


def _return_note(rows: list[dict], key: str) -> str:
    """Plain-English reading of the return-model results."""
    row = next(r for r in rows if r["key"] == key)
    significant = abs(row["ic_tstat"]) >= 2.0
    verdict = ("small but statistically distinguishable from zero" if significant
               else "not statistically distinguishable from zero")
    beats = ("beats" if row["r2_oos"] > 0 else "does not beat")
    return (f"Next-month returns are close to unpredictable. The selected model, {row['label']}, ranks assets with "
            f"a mean rank correlation (IC) of {row['ic_mean']:.3f} (t = {row['ic_tstat']:.1f}), {verdict}, and "
            f"{beats} the historical-mean baseline out of sample (R^2 {row['r2_oos']:.1%}). Harbour therefore does "
            f"not take the size of these forecasts at face value. It keeps their ranking of the assets and sets the "
            f"size of each tilt from the measured IC (alpha = IC x volatility x score), so a model with no skill adds "
            f"no tilt. The tilted returns then enter Black-Litterman at {VIEW_CONFIDENCE:.0%} confidence, so a weak "
            f"signal can nudge the portfolio but never dominate it.")


def walk_forward_evaluate(panel: pd.DataFrame, *, min_train_months: int = MIN_TRAIN_MONTHS,
                          retrain_every_months: int = RETRAIN_EVERY_MONTHS) -> dict:
    """The ``model_eval.json`` payload: accuracy of every candidate, out of sample.

    Every number comes from predictions made before the outcome was known, pooled
    over all assets and all test months.  Volatility is scored on the volatility
    scale; returns are scored against the historical-mean baseline.
    """
    result = _walk_forward(panel, min_train_months, retrain_every_months)
    oos, vol_rows, ret_rows, chosen = result.oos, result.vol_rows, result.ret_rows, result.selected
    dates = oos.index.get_level_values("date")
    return {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "eval_start": dates.min().strftime("%Y-%m-%d"),
        "eval_end": dates.max().strftime("%Y-%m-%d"),
        "n_obs": int(len(oos)),
        "volatility": {
            "target": "Annualised realised volatility over the next calendar month (models fit its log)",
            "selected": chosen["vol"],
            "models": [dict(row) for row in vol_rows],
            "feature_importance": _permutation_importance(panel, chosen["vol"], min_train_months, retrain_every_months),
            "by_asset": _by_asset(oos, chosen["vol"]),
            "sample": _sample_path(oos, chosen["vol"]),
        },
        "returns": {
            "target": "Next-month simple return minus the T-bill return (excess return)",
            "selected": chosen["ret"],
            "models": [dict(row) for row in ret_rows],
            "note": _return_note(ret_rows, chosen["ret"]),
        },
    }


# ----------------------------------------------------------------------------
# Live forecasting
# ----------------------------------------------------------------------------

@dataclass(frozen=True)
class FittedModels:
    """The selected volatility and return models, fitted and ready to score features."""

    asof: pd.Timestamp
    vol_key: str
    ret_key: str
    vol_predict: Predictor
    ret_predict: Predictor

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        """Annualised volatility (``vol``) and monthly excess return (``ret``) per row."""
        return pd.DataFrame({"vol": self.vol_predict(features), "ret": self.ret_predict(features)},
                            index=features.index)


def _target_ended(panel: pd.DataFrame, asof: pd.Timestamp) -> pd.DataFrame:
    """Rows whose target month had finished by ``asof``: all that were knowable then."""
    labels = panel.index.get_level_values("date")
    return panel[_month_closed(labels + pd.offsets.MonthEnd(1), asof)]


def fit_models(panel: pd.DataFrame, asof: pd.Timestamp, selected: dict[str, str] | None = None) -> FittedModels:
    """Fit the selected models on every row whose target month had ended by ``asof``.

    Unless ``selected`` ({"vol": key, "ret": key}) is given, the models are chosen
    by the selection rule on the walk-forward results of the same rows, so the
    choice does not use anything after ``asof``.
    """
    asof = pd.Timestamp(asof)
    train = _target_ended(panel, asof)
    if selected is None:
        selected = _walk_forward(train, MIN_TRAIN_MONTHS, RETRAIN_EVERY_MONTHS).selected
    return FittedModels(
        asof=asof, vol_key=selected["vol"], ret_key=selected["ret"],
        vol_predict=VOL_CANDIDATES[selected["vol"]].fit(train),
        ret_predict=RET_CANDIDATES[selected["ret"]].fit(train),
    )


def return_model_ic(panel: pd.DataFrame, asof: pd.Timestamp, key: str) -> float:
    """Mean monthly rank IC of return model ``key`` over the walk-forward knowable at ``asof``.

    This is the live counterpart of ``known_ic``: the demonstrated skill of the
    return forecaster behind today's views, measured on every out-of-sample month
    whose outcome had been realised by ``asof``.  It is the ``ic_mean`` that
    ``python -m robo.forecast`` reports for the model, and it reuses the cached
    walk-forward that selected the model, so it costs nothing extra.
    """
    result = _walk_forward(_target_ended(panel, pd.Timestamp(asof)), MIN_TRAIN_MONTHS, RETRAIN_EVERY_MONTHS)
    by_key = {row["key"]: row["ic_mean"] for row in result.ret_rows}
    if key not in by_key:
        raise KeyError(f"Unknown return model {key!r}; the candidates are {sorted(by_key)}.")
    return float(by_key[key])


def forecast(prices: pd.DataFrame, macro: pd.DataFrame, asof: pd.Timestamp | None = None,
             models: FittedModels | None = None) -> dict:
    """Forecast volatility and expected excess returns for every ETF as of a date.

    Returns ``vol`` (ML volatility forecast, annualised), ``vol_hist`` (trailing
    one-year realised volatility, for comparison), ``views`` (annualised excess
    return views = 12 x the monthly forecast, ready for Black-Litterman) and the
    keys of the models used.  Only data up to ``asof`` is used, including for
    fitting; ``asof`` defaults to the last date in the data.
    """
    asof = prices.index[-1] if asof is None else prices.loc[:pd.Timestamp(asof)].index[-1]
    prices, macro = prices.loc[:asof], macro.loc[:asof]
    if models is None:
        models = fit_models(build_panel(prices, macro), asof)
    features = features_asof(prices, macro, asof)
    scored = models.predict(features)
    return {
        "asof": asof,
        "vol": scored["vol"],
        "vol_hist": np.exp(features["lrv_252"]),
        "views": scored["ret"] * MONTHS,
        "selected": {"vol": models.vol_key, "ret": models.ret_key},
    }


# ----------------------------------------------------------------------------
# Command line: python -m robo.forecast
# ----------------------------------------------------------------------------

def _json_safe(value):
    """Round floats and turn NaN/inf into null so the file is strict JSON."""
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return round(float(value), 6) if np.isfinite(value) else None
    return value


def _print_summary(payload: dict) -> None:
    vol, ret = payload["volatility"], payload["returns"]
    print(f"\nOut-of-sample {payload['eval_start']} to {payload['eval_end']}, {payload['n_obs']} asset-months\n")
    print(f"{'Volatility model':<30}{'RMSE':>8}{'MAE':>8}{'R2':>8}{'QLIKE':>8}{'DM t':>8}")
    for m in vol["models"]:
        dm = "" if m["dm_t_vs_naive"] is None else f"{m['dm_t_vs_naive']:.2f}"
        flag = " *" if m["key"] == vol["selected"] else ""
        print(f"{m['label'] + flag:<30}{m['rmse']:>8.4f}{m['mae']:>8.4f}{m['r2']:>8.3f}{m['qlike']:>8.4f}{dm:>8}")
    print(f"\n{'Return model':<30}{'R2 oos':>8}{'IC':>8}{'IC t':>8}{'Hit':>8}")
    for m in ret["models"]:
        flag = " *" if m["key"] == ret["selected"] else ""
        print(f"{m['label'] + flag:<30}{m['r2_oos']:>8.4f}{m['ic_mean']:>8.4f}{m['ic_tstat']:>8.2f}{m['hit_rate']:>8.3f}")
    print("\nVolatility feature importance (increase in QLIKE when shuffled)")
    for item in vol["feature_importance"]:
        print(f"  {item['feature']:<30}{item['importance']:>9.4f}")
    print(f"\n{ret['note']}")


def main() -> None:
    """Run the walk-forward evaluation on the data snapshot and write model_eval.json."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    panel = build_panel(load_prices(), load_macro())
    payload = _json_safe(walk_forward_evaluate(panel))
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    target = CACHE_DIR / "model_eval.json"
    with target.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)
    _print_summary(payload)
    print(f"\nWrote {target}")


if __name__ == "__main__":
    main()
