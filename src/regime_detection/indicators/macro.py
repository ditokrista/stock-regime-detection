"""Macro indicators for regime detection."""

from typing import Optional

import numpy as np
import pandas as pd

from regime_detection.core.logging import get_logger

logger = get_logger(__name__)


def compute_yield_curve_slope(
    long_rate: pd.Series,
    short_rate: pd.Series,
    normalize: bool = False,
) -> pd.Series:
    """Compute yield curve slope.

    Args:
        long_rate: Long-term rate (e.g., 10Y Treasury)
        short_rate: Short-term rate (e.g., 2Y Treasury)
        normalize: Whether to normalize by short rate

    Returns:
        Yield curve slope series
    """
    slope = long_rate - short_rate

    if normalize:
        slope = slope / short_rate

    return slope


def compute_yield_curve_curvature(
    long_rate: pd.Series,
    medium_rate: pd.Series,
    short_rate: pd.Series,
) -> pd.Series:
    """Compute yield curve curvature (butterfly).

    Positive = steepening belly
    Negative = flattening belly

    Args:
        long_rate: Long-term rate (e.g., 10Y)
        medium_rate: Medium-term rate (e.g., 5Y)
        short_rate: Short-term rate (e.g., 2Y)

    Returns:
        Curvature series
    """
    # Butterfly: 2 * medium - long - short
    curvature = 2 * medium_rate - long_rate - short_rate

    return curvature


def compute_credit_spread(
    corporate_yield: pd.Series,
    treasury_yield: pd.Series,
) -> pd.Series:
    """Compute credit spread.

    Args:
        corporate_yield: Corporate bond yield (e.g., HYG-equivalent yield)
        treasury_yield: Treasury yield

    Returns:
        Credit spread series
    """
    spread = corporate_yield - treasury_yield

    return spread


def compute_credit_spread_from_returns(
    credit_etf_returns: pd.Series,
    treasury_etf_returns: pd.Series,
    window: int = 21,
) -> pd.Series:
    """Compute credit spread proxy from ETF returns.

    When credit underperforms treasuries, spreads are widening.

    Args:
        credit_etf_returns: Credit ETF returns (e.g., HYG)
        treasury_etf_returns: Treasury ETF returns (e.g., TLT)
        window: Rolling window for smoothing

    Returns:
        Credit spread proxy series
    """
    # Relative performance
    spread_proxy = credit_etf_returns - treasury_etf_returns

    # Cumulative over window (negative = widening spreads)
    cumulative_spread = (1 + spread_proxy).rolling(window=window).apply(
        lambda x: np.prod(x) - 1
    )

    return cumulative_spread


def compute_pmi_diffusion(
    pmi_series: pd.Series,
    expansion_threshold: float = 50.0,
) -> pd.DataFrame:
    """Process PMI diffusion index.

    PMI > 50 = Expansion
    PMI < 50 = Contraction

    Args:
        pmi_series: PMI index series
        expansion_threshold: Threshold for expansion (default 50)

    Returns:
        DataFrame with PMI metrics
    """
    # Expansion indicator
    expansion = (pmi_series > expansion_threshold).astype(int)

    # Distance from threshold
    distance = pmi_series - expansion_threshold

    # Rate of change
    momentum = pmi_series.diff()

    # 3-month momentum
    momentum_3m = pmi_series.diff(3)

    return pd.DataFrame({
        "pmi": pmi_series,
        "expansion": expansion,
        "distance_from_50": distance,
        "momentum": momentum,
        "momentum_3m": momentum_3m,
    })


def compute_inflation_expectation(
    tip_yield: pd.Series,
    nominal_yield: pd.Series,
) -> pd.Series:
    """Compute breakeven inflation expectation.

    Args:
        tip_yield: TIPS yield
        nominal_yield: Nominal Treasury yield

    Returns:
        Breakeven inflation series
    """
    breakeven = nominal_yield - tip_yield

    return breakeven


def compute_real_rate(
    nominal_yield: pd.Series,
    inflation_expectation: pd.Series,
) -> pd.Series:
    """Compute real interest rate.

    Args:
        nominal_yield: Nominal yield
        inflation_expectation: Expected inflation

    Returns:
        Real rate series
    """
    real_rate = nominal_yield - inflation_expectation

    return real_rate


def compute_financial_conditions_index(
    components: dict,
    weights: Optional[dict] = None,
) -> pd.Series:
    """Compute a simple financial conditions index.

    Args:
        components: Dictionary of {name: series} for each component
        weights: Optional weights for each component

    Returns:
        Financial conditions index
    """
    if weights is None:
        # Equal weights
        weights = {k: 1.0 / len(components) for k in components}

    # Normalize each component
    normalized = {}
    for name, series in components.items():
        mean = series.rolling(window=252).mean()
        std = series.rolling(window=252).std()
        normalized[name] = (series - mean) / std

    # Combine
    fci = pd.Series(0, index=next(iter(components.values())).index)
    for name, norm_series in normalized.items():
        fci = fci + norm_series * weights.get(name, 0)

    return fci


def compute recession_probability(
    yield_curve_slope: pd.Series,
    credit_spread: pd.Series,
    unemployment_change: pd.Series,
    weights: Optional[dict] = None,
) -> pd.Series:
    """Compute simple recession probability indicator.

    Higher values indicate higher recession probability.

    Args:
        yield_curve_slope: 10Y-2Y spread
        credit_spread: Credit spread
        unemployment_change: Change in unemployment rate
        weights: Optional weights

    Returns:
        Recession probability proxy (not calibrated)
    """
    if weights is None:
        weights = {
            "yield_curve": 0.4,
            "credit_spread": 0.35,
            "unemployment": 0.25,
        }

    # Normalize each component
    # Inverted yield curve (negative slope) is recessionary
    yc_normalized = -yield_curve_slope

    # Wider credit spreads are recessionary
    cs_normalized = credit_spread

    # Rising unemployment is recessionary
    ue_normalized = unemployment_change

    # Combine
    prob = (
        yc_normalized * weights["yield_curve"] +
        cs_normalized * weights["credit_spread"] +
        ue_normalized * weights["unemployment"]
    )

    return prob
