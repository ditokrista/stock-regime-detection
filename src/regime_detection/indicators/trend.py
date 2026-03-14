"""Trend indicators for regime detection."""

from typing import Tuple

import numpy as np
import pandas as pd

from regime_detection.core.logging import get_logger

logger = get_logger(__name__)


def compute_adx(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    window: int = 14,
) -> pd.DataFrame:
    """Compute Average Directional Index (ADX).

    ADX measures trend strength regardless of direction.

    Args:
        high: High prices
        low: Low prices
        close: Close prices
        window: ADX period

    Returns:
        DataFrame with ADX, +DI, -DI columns
    """
    # True Range
    tr1 = high - low
    tr2 = abs(high - close.shift(1))
    tr3 = abs(low - close.shift(1))
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    # Directional Movement
    up_move = high - high.shift(1)
    down_move = low.shift(1) - low

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0)

    # Smoothed values
    atr = pd.Series(tr).rolling(window=window).mean()
    plus_di = 100 * pd.Series(plus_dm).rolling(window=window).mean() / atr
    minus_di = 100 * pd.Series(minus_dm).rolling(window=window).mean() / atr

    # Directional Index
    dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di)

    # Average Directional Index
    adx = dx.rolling(window=window).mean()

    return pd.DataFrame({
        "adx": adx,
        "plus_di": plus_di,
        "minus_di": minus_di,
    })


def compute_hurst_exponent(
    series: pd.Series,
    max_lag: int = 20,
) -> float:
    """Compute Hurst exponent for a series.

    H < 0.5: Mean-reverting
    H = 0.5: Random walk
    H > 0.5: Trending

    Args:
        series: Price or return series
        max_lag: Maximum lag for regression

    Returns:
        Hurst exponent
    """
    lags = range(2, max_lag)
    tau = []

    for lag in lags:
        # Variance of lagged differences
        tau.append(np.sqrt(np.std(series.diff(lag))))

    # Linear regression on log-log
    lags_log = np.log(lags)
    tau_log = np.log(tau)

    # Polyfit for slope
    poly = np.polyfit(lags_log, tau_log, 1)
    hurst = poly[0] * 2  # Hurst = 2 * slope

    return hurst


def compute_rolling_hurst(
    prices: pd.Series,
    window: int = 252,
    max_lag: int = 20,
) -> pd.Series:
    """Compute rolling Hurst exponent.

    Args:
        prices: Price series
        window: Rolling window
        max_lag: Maximum lag for Hurst calculation

    Returns:
        Rolling Hurst exponent series
    """
    hurst_values = []

    for i in range(window, len(prices)):
        window_data = prices.iloc[i - window : i]
        try:
            h = compute_hurst_exponent(window_data, max_lag)
            hurst_values.append(h)
        except Exception:
            hurst_values.append(np.nan)

    index = prices.index[window:]
    return pd.Series(hurst_values, index=index)


def compute_ma_slope(
    prices: pd.Series,
    short_window: int = 50,
    long_window: int = 200,
    slope_window: int = 5,
) -> pd.DataFrame:
    """Compute moving average slope indicators.

    Args:
        prices: Price series
        short_window: Short MA period
        long_window: Long MA period
        slope_window: Window for slope calculation

    Returns:
        DataFrame with MA values and slopes
    """
    # Moving averages
    ma_short = prices.rolling(window=short_window).mean()
    ma_long = prices.rolling(window=long_window).mean()

    # Slopes (rate of change)
    ma_short_slope = ma_short.diff(slope_window) / ma_short.shift(slope_window)
    ma_long_slope = ma_long.diff(slope_window) / ma_long.shift(slope_window)

    # Crossover signal
    crossover = ((ma_short > ma_long).astype(int) -
                 (ma_short < ma_long).astype(int))

    return pd.DataFrame({
        "ma_short": ma_short,
        "ma_long": ma_long,
        "ma_short_slope": ma_short_slope,
        "ma_long_slope": ma_long_slope,
        "crossover_signal": crossover,
    })


def compute_momentum_zscore(
    returns: pd.Series,
    window: int = 20,
    zscore_window: int = 252,
) -> pd.Series:
    """Compute momentum as z-scored cumulative returns.

    Args:
        returns: Return series
        window: Momentum accumulation window
        zscore_window: Window for z-score normalization

    Returns:
        Momentum z-score series
    """
    # Cumulative returns over window
    momentum = (1 + returns).rolling(window=window).apply(
        lambda x: np.prod(x) - 1
    )

    # Z-score normalization
    rolling_mean = momentum.rolling(window=zscore_window, min_periods=zscore_window // 2).mean()
    rolling_std = momentum.rolling(window=zscore_window, min_periods=zscore_window // 2).std()

    zscore = (momentum - rolling_mean) / rolling_std

    return zscore


def compute_trend_strength(
    prices: pd.Series,
    window: int = 20,
) -> pd.Series:
    """Compute trend strength as R-squared of price vs time.

    Higher R-squared indicates stronger trend.

    Args:
        prices: Price series
        window: Rolling window

    Returns:
        Trend strength (R-squared) series
    """
    r_squared_values = []

    for i in range(window, len(prices)):
        window_prices = prices.iloc[i - window : i]

        # Linear regression: price ~ time
        x = np.arange(window)
        y = window_prices.values

        # R-squared calculation
        slope, intercept = np.polyfit(x, y, 1)
        y_pred = slope * x + intercept
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r_squared = 1 - (ss_res / ss_tot)

        r_squared_values.append(r_squared)

    index = prices.index[window:]
    return pd.Series(r_squared_values, index=index)
