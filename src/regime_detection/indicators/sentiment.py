"""Sentiment indicators for regime detection."""

from typing import Optional

import numpy as np
import pandas as pd

from regime_detection.core.logging import get_logger

logger = get_logger(__name__)


def compute_put_call_ratio(
    put_volume: pd.Series,
    call_volume: pd.Series,
    smoothing: int = 5,
) -> pd.Series:
    """Compute put/call ratio.

    High ratio = bearish sentiment
    Low ratio = bullish sentiment (potential contrarian signal)

    Args:
        put_volume: Put option volume
        call_volume: Call option volume
        smoothing: Smoothing window

    Returns:
        Put/call ratio series
    """
    ratio = put_volume / call_volume

    if smoothing > 1:
        ratio = ratio.rolling(window=smoothing).mean()

    return ratio


def compute_bull_bear_spread(
    bulls: pd.Series,
    bears: pd.Series,
) -> pd.DataFrame:
    """Compute AAII bull-bear sentiment spread.

    Args:
        bulls: Percentage of bullish respondents
        bears: Percentage of bearish respondents

    Returns:
        DataFrame with sentiment metrics
    """
    spread = bulls - bears

    # Neutral percentage
    neutral = 100 - bulls - bears

    # Z-score of spread
    spread_zscore = (spread - spread.rolling(window=52).mean()) / spread.rolling(window=52).std()

    return pd.DataFrame({
        "bull_pct": bulls,
        "bear_pct": bears,
        "neutral_pct": neutral,
        "spread": spread,
        "spread_zscore": spread_zscore,
    })


def compute_fund_flow_zscore(
    fund_flows: pd.Series,
    window: int = 52,
) -> pd.Series:
    """Compute fund flow z-score.

    Large inflows/outflows indicate sentiment extremes.

    Args:
        fund_flows: Weekly or monthly fund flow series
        window: Rolling window for normalization

    Returns:
        Fund flow z-score series
    """
    mean = fund_flows.rolling(window=window, min_periods=window // 2).mean()
    std = fund_flows.rolling(window=window, min_periods=window // 2).std()

    zscore = (fund_flows - mean) / std

    return zscore


def compute_sentiment_composite(
    components: dict,
    weights: Optional[dict] = None,
    window: int = 52,
) -> pd.Series:
    """Compute composite sentiment indicator.

    Args:
        components: Dictionary of {name: series} for sentiment components
        weights: Optional weights (default: equal weight)
        window: Window for normalization

    Returns:
        Composite sentiment z-score
    """
    if weights is None:
        weights = {k: 1.0 / len(components) for k in components}

    # Normalize each component
    normalized = {}
    for name, series in components.items():
        mean = series.rolling(window=window).mean()
        std = series.rolling(window=window).std()
        normalized[name] = (series - mean) / std

    # Combine
    composite = pd.Series(0, index=next(iter(components.values())).index)
    for name, norm_series in normalized.items():
        composite = composite + norm_series * weights.get(name, 0)

    return composite


def compute_vix_term_structure_signal(
    vix: pd.Series,
    vix3m: pd.Series,
    threshold: float = 0.0,
) -> pd.Series:
    """Compute VIX term structure signal.

    Backwardation (short > long) is bearish/crisis signal.

    Args:
        vix: VIX index
        vix3m: 3-month VIX
        threshold: Threshold for signal

    Returns:
        Signal series (-1 = backwardation, 0 = flat, 1 = contango)
    """
    slope = vix3m - vix

    signal = np.where(slope > threshold, 1, np.where(slope < -threshold, -1, 0))

    return pd.Series(signal, index=vix.index)


def compute_vvix_signal(
    vvix: pd.Series,
    window: int = 252,
    high_threshold: float = 1.5,
    low_threshold: float = 0.75,
) -> pd.Series:
    """Compute VVIX (vol-of-vol) signal.

    VVIX measures expected volatility of VIX options.

    Args:
        vvix: VVIX index
        window: Window for percentile calculation
        high_threshold: High percentile threshold
        low_threshold: Low percentile threshold

    Returns:
        Signal series (1 = high fear, -1 = complacency, 0 = neutral)
    """
    # Percentile rank
    percentile = vvix.rolling(window=window).rank(pct=True)

    signal = np.where(
        percentile > high_threshold, 1,
        np.where(percentile < low_threshold, -1, 0)
    )

    return pd.Series(signal, index=vvix.index)


def compute_margin_debt_indicator(
    margin_debt: pd.Series,
    window: int = 12,  # Monthly data
) -> pd.DataFrame:
    """Compute margin debt indicator.

    Rising margin debt can indicate excessive bullishness.

    Args:
        margin_debt: Margin debt series (monthly)
        window: Window for year-over-year calculation

    Returns:
        DataFrame with margin debt metrics
    """
    # Year-over-year change
    yoy_change = margin_debt.pct_change(periods=12)

    # Z-score
    mean = margin_debt.rolling(window=window * 5).mean()
    std = margin_debt.rolling(window=window * 5).std()
    zscore = (margin_debt - mean) / std

    return pd.DataFrame({
        "margin_debt": margin_debt,
        "yoy_change": yoy_change,
        "zscore": zscore,
    })


def compute_short_interest_ratio(
    short_interest: pd.Series,
    float_shares: pd.Series,
) -> pd.Series:
    """Compute short interest ratio.

    Args:
        short_interest: Shares short
        float_shares: Float shares outstanding

    Returns:
        Short interest ratio series
    """
    return short_interest / float_shares


def compute_rsi_sentiment(
    prices: pd.Series,
    window: int = 14,
    overbought: float = 70,
    oversold: float = 30,
) -> pd.DataFrame:
    """Compute RSI as a sentiment indicator.

    Args:
        prices: Price series
        window: RSI window
        overbought: Overbought threshold
        oversold: Oversold threshold

    Returns:
        DataFrame with RSI and signals
    """
    # RSI calculation
    delta = prices.diff()
    gain = delta.where(delta > 0, 0)
    loss = -delta.where(delta < 0, 0)

    avg_gain = gain.rolling(window=window).mean()
    avg_loss = loss.rolling(window=window).mean()

    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))

    # Signals
    signal = np.where(
        rsi > overbought, -1,  # Overbought
        np.where(rsi < oversold, 1, 0)  # Oversold
    )

    return pd.DataFrame({
        "rsi": rsi,
        "signal": signal,
        "overbought": (rsi > overbought).astype(int),
        "oversold": (rsi < oversold).astype(int),
    })
