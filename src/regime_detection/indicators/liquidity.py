"""Liquidity indicators for regime detection."""

import numpy as np
import pandas as pd

from regime_detection.core.logging import get_logger

logger = get_logger(__name__)


def compute_amihud_illiquidity(
    returns: pd.Series,
    volume: pd.Series,
    window: int = 21,
) -> pd.Series:
    """Compute Amihud illiquidity ratio.

    ILLIQ = |return| / volume
    Higher values indicate lower liquidity.

    Args:
        returns: Return series
        volume: Volume series
        window: Rolling window for averaging

    Returns:
        Amihud illiquidity series
    """
    # Daily illiquidity
    daily_illiq = abs(returns) / volume

    # Rolling average
    illiq = daily_illiq.rolling(window=window, min_periods=window // 2).mean()

    return illiq


def compute_volume_zscore(
    volume: pd.Series,
    window: int = 21,
) -> pd.Series:
    """Compute volume z-score.

    High z-scores indicate unusual volume (potential regime change).

    Args:
        volume: Volume series
        window: Rolling window for normalization

    Returns:
        Volume z-score series
    """
    rolling_mean = volume.rolling(window=window, min_periods=window // 2).mean()
    rolling_std = volume.rolling(window=window, min_periods=window // 2).std()

    zscore = (volume - rolling_mean) / rolling_std

    return zscore


def compute_bid_ask_proxy(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
) -> pd.Series:
    """Compute bid-ask spread proxy from high-low range.

    Corwin & Schultz (2012) spread estimator.

    Args:
        high: High prices
        low: Low prices
        close: Close prices

    Returns:
        Spread proxy series
    """
    # High-low ratio
    beta = (np.log(high / low) ** 2).rolling(window=2).sum()

    # Gamma (consecutive days)
    high_2d = high.rolling(window=2).max()
    low_2d = low.rolling(window=2).min()
    gamma = np.log(high_2d / low_2d) ** 2

    # Alpha
    alpha = (np.sqrt(2 * beta) - np.sqrt(beta)) / (3 - 2 * np.sqrt(2)) - np.sqrt(gamma / (3 - 2 * np.sqrt(2)))

    # Spread estimate
    spread = 2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))

    return spread


def compute_rolling_volume_trend(
    volume: pd.Series,
    short_window: int = 5,
    long_window: int = 20,
) -> pd.Series:
    """Compute volume trend indicator.

    Compares short-term vs long-term volume.

    Args:
        volume: Volume series
        short_window: Short-term window
        long_window: Long-term window

    Returns:
        Volume trend ratio (>1 means increasing volume)
    """
    short_avg = volume.rolling(window=short_window).mean()
    long_avg = volume.rolling(window=long_window).mean()

    return short_avg / long_avg


def compute_turnover_ratio(
    volume: pd.Series,
    shares_outstanding: pd.Series,
) -> pd.Series:
    """Compute turnover ratio.

    Args:
        volume: Trading volume
        shares_outstanding: Shares outstanding

    Returns:
        Turnover ratio series
    """
    return volume / shares_outstanding


def compute_kyle_lambda(
    price_change: pd.Series,
    volume: pd.Series,
    window: int = 21,
) -> pd.Series:
    """Compute Kyle's lambda (price impact measure).

    Lambda = |price_change| / sqrt(volume)
    Higher lambda = lower liquidity.

    Args:
        price_change: Price change (or return)
        volume: Volume
        window: Rolling window

    Returns:
        Kyle's lambda series
    """
    # Daily lambda
    daily_lambda = abs(price_change) / np.sqrt(volume)

    # Rolling average
    lambda_series = daily_lambda.rolling(window=window, min_periods=window // 2).mean()

    return lambda_series


def compute_order_flow_imbalance_proxy(
    close: pd.Series,
    volume: pd.Series,
    window: int = 5,
) -> pd.Series:
    """Compute order flow imbalance proxy.

    Uses close-to-close price changes and volume as a rough proxy.

    Args:
        close: Close prices
        volume: Volume
        window: Smoothing window

    Returns:
        Order flow imbalance proxy
    """
    # Price change direction
    direction = np.sign(close.diff())

    # Signed volume
    signed_volume = direction * volume

    # Cumulative over window
    imbalance = signed_volume.rolling(window=window).sum() / volume.rolling(window=window).sum()

    return imbalance


def compute_liquidity_crash_indicator(
    volume: pd.Series,
    threshold: float = -2.0,
    window: int = 21,
) -> pd.Series:
    """Identify liquidity crash periods.

    When volume z-score drops below threshold.

    Args:
        volume: Volume series
        threshold: Z-score threshold
        window: Rolling window

    Returns:
        Binary indicator (1 = liquidity crash)
    """
    vol_zscore = compute_volume_zscore(volume, window)
    crash_indicator = (vol_zscore < threshold).astype(int)

    return crash_indicator
