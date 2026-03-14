"""Volatility indicators for regime detection."""

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from regime_detection.core.logging import get_logger

logger = get_logger(__name__)


def compute_realized_vol(
    returns: pd.Series,
    window: int = 21,
    annualize: bool = True,
) -> pd.Series:
    """Compute rolling realized volatility.

    Args:
        returns: Log returns series
        window: Rolling window in days
        annualize: Whether to annualize (multiply by sqrt(252))

    Returns:
        Rolling realized volatility series
    """
    vol = returns.rolling(window=window, min_periods=window // 2).std()
    if annualize:
        vol = vol * np.sqrt(252)
    return vol


def compute_parkinson_vol(
    high: pd.Series,
    low: pd.Series,
    window: int = 21,
    annualize: bool = True,
) -> pd.Series:
    """Compute Parkinson volatility estimator.

    Uses high-low range, more efficient than close-to-close.

    Args:
        high: High prices
        low: Low prices
        window: Rolling window
        annualize: Whether to annualize

    Returns:
        Parkinson volatility series
    """
    # Parkinson factor
    k = 1.0 / (4.0 * np.log(2))

    # Daily volatility from high-low range
    hl_var = k * (np.log(high / low) ** 2)

    # Rolling average
    park_vol = np.sqrt(hl_var.rolling(window=window, min_periods=window // 2).mean())

    if annualize:
        park_vol = park_vol * np.sqrt(252)

    return park_vol


def compute_garman_klass_vol(
    open_price: pd.Series,
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    window: int = 21,
    annualize: bool = True,
) -> pd.Series:
    """Compute Garman-Klass volatility estimator.

    Uses OHLC data for more efficient estimation.

    Args:
        open_price: Open prices
        high: High prices
        low: Low prices
        close: Close prices
        window: Rolling window
        annualize: Whether to annualize

    Returns:
        Garman-Klass volatility series
    """
    # Log prices
    log_hl = np.log(high / low)
    log_co = np.log(close / open_price)

    # Garman-Klass variance estimator
    gk_var = 0.5 * (log_hl ** 2) - (2 * np.log(2) - 1) * (log_co ** 2)

    # Rolling average
    gk_vol = np.sqrt(gk_var.rolling(window=window, min_periods=window // 2).mean())

    if annualize:
        gk_vol = gk_vol * np.sqrt(252)

    return gk_vol


def fit_garch(
    returns: pd.Series,
    p: int = 1,
    q: int = 1,
) -> Tuple[pd.Series, dict]:
    """Fit GARCH(p,q) model and return conditional volatility.

    Args:
        returns: Return series (in % or decimal)
        p: GARCH order
        q: ARCH order

    Returns:
        Tuple of (conditional_volatility, model_params)
    """
    try:
        from arch import arch_model
    except ImportError:
        logger.error("arch package required for GARCH fitting")
        raise

    # Scale returns for numerical stability
    scaled_returns = returns * 100

    # Fit GARCH model
    model = arch_model(scaled_returns.dropna(), vol="Garch", p=p, q=q, dist="normal")
    result = model.fit(disp="off")

    # Conditional volatility (annualized)
    cond_vol = result.conditional_volatility / 100 * np.sqrt(252)

    # Extract parameters
    params = {
        "mu": result.params["mu"],
        "omega": result.params["omega"],
        "alpha[1]": result.params["alpha[1]"],
        "beta[1]": result.params["beta[1]"],
        "persistence": result.params["alpha[1]"] + result.params["beta[1]"],
    }

    logger.debug(
        "GARCH model fitted",
        persistence=params["persistence"],
        n_obs=len(returns),
    )

    return cond_vol, params


def compute_vol_term_structure(
    vix: pd.Series,
    vix3m: pd.Series,
) -> pd.DataFrame:
    """Compute VIX term structure slope and related metrics.

    Args:
        vix: VIX index (1-month implied vol)
        vix3m: 3-month VIX

    Returns:
        DataFrame with term structure metrics
    """
    # Term structure slope (contango vs backwardation)
    slope = vix3m - vix

    # Slope as percentage of VIX
    slope_pct = slope / vix

    # Contango indicator (> 0 means contango, < 0 means backwardation)
    contango = (slope > 0).astype(int)

    return pd.DataFrame({
        "vix": vix,
        "vix3m": vix3m,
        "term_structure_slope": slope,
        "term_structure_slope_pct": slope_pct,
        "contango": contango,
        "backwardation": (contango == 0).astype(int),
    })


def compute_vol_of_vol(
    vix: pd.Series,
    window: int = 21,
) -> pd.Series:
    """Compute volatility of volatility.

    Args:
        vix: VIX index series
        window: Rolling window for vol-of-vol calculation

    Returns:
        Vol-of-vol series
    """
    # Daily VIX changes
    vix_returns = vix.pct_change()

    # Rolling std of VIX returns
    vol_of_vol = vix_returns.rolling(window=window).std() * np.sqrt(252)

    return vol_of_vol


def compute_vol_percentile(
    vol: pd.Series,
    lookback: int = 252,
) -> pd.Series:
    """Compute rolling volatility percentile.

    Useful for threshold-based regime classification.

    Args:
        vol: Volatility series
        lookback: Lookback period for percentile calculation

    Returns:
        Percentile series (0-100)
    """
    return vol.rolling(window=lookback, min_periods=lookback // 2).apply(
        lambda x: (x.iloc[-1] > x.iloc[:-1]).mean() * 100
    )
