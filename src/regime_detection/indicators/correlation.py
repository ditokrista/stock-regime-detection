"""Correlation indicators for regime detection."""

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from regime_detection.core.logging import get_logger

logger = get_logger(__name__)


def compute_rolling_correlation(
    returns: pd.DataFrame,
    window: int = 63,
    method: str = "pearson",
) -> Dict[str, pd.DataFrame]:
    """Compute rolling correlation matrices.

    Args:
        returns: DataFrame of returns (columns are symbols)
        window: Rolling window
        method: Correlation method ('pearson', 'spearman', 'kendall')

    Returns:
        Dictionary with correlation matrices indexed by date
    """
    correlations = {}

    for end_date in returns.index[window:]:
        window_data = returns.loc[:end_date].tail(window)

        if len(window_data) < window // 2:
            continue

        corr_matrix = window_data.corr(method=method)
        correlations[end_date] = corr_matrix

    logger.debug(
        "Computed rolling correlations",
        n_matrices=len(correlations),
        window=window,
    )

    return correlations


def compute_avg_pairwise_correlation(
    returns: pd.DataFrame,
    window: int = 63,
) -> pd.Series:
    """Compute average pairwise correlation over time.

    Higher correlation indicates market stress (all assets move together).

    Args:
        returns: DataFrame of returns
        window: Rolling window

    Returns:
        Average correlation series
    """
    avg_corrs = []

    for i in range(window, len(returns)):
        window_data = returns.iloc[i - window : i]

        corr_matrix = window_data.corr()

        # Extract upper triangle (excluding diagonal)
        mask = np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
        upper_tri = corr_matrix.where(mask)

        # Mean correlation
        avg_corr = upper_tri.stack().mean()
        avg_corrs.append(avg_corr)

    index = returns.index[window:]
    return pd.Series(avg_corrs, index=index)


def compute_correlation_dispersion(
    returns: pd.DataFrame,
    window: int = 63,
) -> pd.Series:
    """Compute correlation dispersion (cross-sectional std of correlations).

    High dispersion indicates heterogeneous market behavior.
    Low dispersion during crises (all correlations go to 1).

    Args:
        returns: DataFrame of returns
        window: Rolling window

    Returns:
        Correlation dispersion series
    """
    dispersions = []

    for i in range(window, len(returns)):
        window_data = returns.iloc[i - window : i]

        corr_matrix = window_data.corr()

        # Extract upper triangle
        mask = np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
        upper_tri = corr_matrix.where(mask)

        # Dispersion (std of correlations)
        dispersion = upper_tri.stack().std()
        dispersions.append(dispersion)

    index = returns.index[window:]
    return pd.Series(dispersions, index=index)


def compute_correlation_to_benchmark(
    returns: pd.DataFrame,
    benchmark: str = "SPY",
    window: int = 63,
) -> pd.DataFrame:
    """Compute rolling correlation of each asset to benchmark.

    Args:
        returns: DataFrame of returns
        benchmark: Benchmark symbol
        window: Rolling window

    Returns:
        DataFrame of correlations to benchmark
    """
    if benchmark not in returns.columns:
        raise ValueError(f"Benchmark {benchmark} not in returns DataFrame")

    correlations = {}

    for symbol in returns.columns:
        if symbol == benchmark:
            continue

        corr = returns[symbol].rolling(window=window).corr(returns[benchmark])
        correlations[symbol] = corr

    return pd.DataFrame(correlations)


def compute_correlation_stability(
    returns: pd.DataFrame,
    short_window: int = 21,
    long_window: int = 63,
) -> pd.Series:
    """Compute correlation stability index.

    Measures how much correlations have changed recently vs historically.
    High values indicate unstable correlations (regime transition).

    Args:
        returns: DataFrame of returns
        short_window: Short-term correlation window
        long_window: Long-term correlation window

    Returns:
        Correlation stability series (lower = more stable)
    """
    stability_scores = []

    for i in range(long_window, len(returns)):
        # Short-term correlation
        short_data = returns.iloc[i - short_window : i]
        short_corr = short_data.corr()

        # Long-term correlation
        long_data = returns.iloc[i - long_window : i]
        long_corr = long_data.corr()

        # Frobenius norm of difference
        diff = np.linalg.norm(short_corr.values - long_corr.values, "fro")
        stability_scores.append(diff)

    index = returns.index[long_window:]
    return pd.Series(stability_scores, index=index)


def compute_tail_correlation(
    returns: pd.DataFrame,
    threshold: float = -0.02,  # -2% daily return
    window: int = 252,
) -> pd.Series:
    """Compute correlation during tail events (large down moves).

    Tail correlation tends to increase during crises.

    Args:
        returns: DataFrame of returns
        threshold: Threshold for tail event (negative return)
        window: Lookback window for computing

    Returns:
        Average tail correlation series
    """
    tail_corrs = []

    for i in range(window, len(returns)):
        window_data = returns.iloc[i - window : i]

        # Identify tail days
        tail_mask = window_data.lt(threshold).any(axis=1)
        tail_days = window_data[tail_mask]

        if len(tail_days) < 10:
            tail_corrs.append(np.nan)
            continue

        # Correlation on tail days
        tail_corr_matrix = tail_days.corr()
        mask = np.triu(np.ones(tail_corr_matrix.shape), k=1).astype(bool)
        upper_tri = tail_corr_matrix.where(mask)
        avg_tail_corr = upper_tri.stack().mean()

        tail_corrs.append(avg_tail_corr)

    index = returns.index[window:]
    return pd.Series(tail_corrs, index=index)
