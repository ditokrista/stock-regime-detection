"""Evaluation metrics for regime detection models."""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from regime_detection.core.logging import get_logger

logger = get_logger(__name__)


def compute_regime_stability(
    regimes: pd.Series,
    min_duration: int = 5,
) -> Dict[str, float]:
    """Compute regime stability metrics.

    Measures how long regimes persist on average.

    Args:
        regimes: Series of regime labels
        min_duration: Minimum duration to count as stable

    Returns:
        Dictionary of stability metrics
    """
    # Find regime changes
    changes = regimes.diff().fillna(0) != 0
    change_indices = changes[changes].index

    # Compute durations
    durations = []
    current_start = regimes.index[0]

    for change_idx in change_indices:
        duration = len(regimes.loc[current_start:change_idx])
        durations.append(duration)
        current_start = change_idx

    # Add last duration
    durations.append(len(regimes.loc[current_start:]))

    # Compute metrics
    durations = np.array(durations)

    return {
        "mean_duration": float(np.mean(durations)),
        "median_duration": float(np.median(durations)),
        "max_duration": float(np.max(durations)),
        "min_duration": float(np.min(durations)),
        "n_regime_changes": len(change_indices),
        "stability_ratio": float(np.mean(durations >= min_duration)),
    }


def compute_transition_frequency(
    regimes: pd.Series,
    normalize: bool = True,
) -> pd.DataFrame:
    """Compute regime transition frequency matrix.

    Args:
        regimes: Series of regime labels
        normalize: Whether to normalize by row

    Returns:
        Transition frequency DataFrame
    """
    unique_regimes = sorted(regimes.dropna().unique())
    n = len(unique_regimes)

    # Count transitions
    counts = np.zeros((n, n))
    regime_to_idx = {r: i for i, r in enumerate(unique_regimes)}

    for i in range(len(regimes) - 1):
        if pd.notna(regimes.iloc[i]) and pd.notna(regimes.iloc[i + 1]):
            from_idx = regime_to_idx[regimes.iloc[i]]
            to_idx = regime_to_idx[regimes.iloc[i + 1]]
            counts[from_idx, to_idx] += 1

    # Normalize
    if normalize:
        row_sums = counts.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        counts = counts / row_sums

    # Create DataFrame
    labels = [f"regime_{r}" for r in unique_regimes]
    return pd.DataFrame(counts, index=labels, columns=labels)


def compute_model_concordance(
    predictions: Dict[str, pd.Series],
) -> pd.DataFrame:
    """Compute concordance between multiple models.

    Args:
        predictions: Dictionary mapping model name to predictions

    Returns:
        Concordance matrix
    """
    model_names = list(predictions.keys())
    n = len(model_names)

    concordance = np.ones((n, n))

    for i in range(n):
        for j in range(i + 1, n):
            pred_i = predictions[model_names[i]]
            pred_j = predictions[model_names[j]]

            # Align indices
            common_idx = pred_i.index.intersection(pred_j.index)
            if len(common_idx) == 0:
                concordance[i, j] = 0
                concordance[j, i] = 0
                continue

            # Agreement rate
            agreement = (pred_i.loc[common_idx] == pred_j.loc[common_idx]).mean()
            concordance[i, j] = agreement
            concordance[j, i] = agreement

    return pd.DataFrame(concordance, index=model_names, columns=model_names)


def compute_regime_conditional_sharpe(
    returns: pd.Series,
    regimes: pd.Series,
    annualize: bool = True,
) -> pd.DataFrame:
    """Compute Sharpe ratio conditioned on regime.

    Args:
        returns: Return series
        regimes: Regime labels
        annualize: Whether to annualize

    Returns:
        DataFrame with regime-conditional metrics
    """
    # Align series
    common_idx = returns.index.intersection(regimes.index)
    returns = returns.loc[common_idx]
    regimes = regimes.loc[common_idx]

    unique_regimes = sorted(regimes.dropna().unique())

    results = []

    for regime in unique_regimes:
        mask = regimes == regime
        regime_returns = returns[mask]

        if len(regime_returns) == 0:
            continue

        mean_ret = regime_returns.mean()
        std_ret = regime_returns.std()

        if annualize:
            mean_ret = mean_ret * 252
            std_ret = std_ret * np.sqrt(252)

        sharpe = mean_ret / std_ret if std_ret > 0 else 0

        results.append({
            "regime": regime,
            "n_observations": len(regime_returns),
            "mean_return": mean_ret,
            "volatility": std_ret,
            "sharpe_ratio": sharpe,
            "min_return": regime_returns.min(),
            "max_return": regime_returns.max(),
            "positive_pct": (regime_returns > 0).mean(),
        })

    return pd.DataFrame(results)


def compute_regime_turnover(
    regimes: pd.Series,
    window: int = 21,
) -> pd.Series:
    """Compute regime turnover (number of changes in window).

    High turnover suggests unstable regime identification.

    Args:
        regimes: Series of regime labels
        window: Rolling window

    Returns:
        Turnover series
    """
    changes = (regimes.diff().fillna(0) != 0).astype(int)
    turnover = changes.rolling(window=window).sum()

    return turnover


def compute_regime_persistence(
    regimes: pd.Series,
) -> Dict[int, float]:
    """Compute persistence probability for each regime.

    Probability of staying in the same regime.

    Args:
        regimes: Series of regime labels

    Returns:
        Dictionary mapping regime to persistence probability
    """
    unique_regimes = sorted(regimes.dropna().unique())
    persistence = {}

    for regime in unique_regimes:
        # Find all occurrences
        regime_mask = regimes == regime
        regime_indices = regime_mask[regime_mask].index

        if len(regime_indices) == 0:
            persistence[regime] = 0
            continue

        # Count how many times next period is also this regime
        stay_count = 0
        total_count = 0

        for idx in regime_indices[:-1]:
            next_idx = regimes.index[regimes.index.get_loc(idx) + 1]
            if regimes.loc[next_idx] == regime:
                stay_count += 1
            total_count += 1

        persistence[regime] = stay_count / total_count if total_count > 0 else 0

    return persistence


def compute_regime_statistics(
    returns: pd.Series,
    regimes: pd.Series,
) -> pd.DataFrame:
    """Compute comprehensive statistics by regime.

    Args:
        returns: Return series
        regimes: Regime labels

    Returns:
        DataFrame with statistics per regime
    """
    common_idx = returns.index.intersection(regimes.index)
    returns = returns.loc[common_idx]
    regimes = regimes.loc[common_idx]

    unique_regimes = sorted(regimes.dropna().unique())

    stats = []

    for regime in unique_regimes:
        mask = regimes == regime
        regime_returns = returns[mask]

        if len(regime_returns) < 5:
            continue

        stats.append({
            "regime": regime,
            "count": len(regime_returns),
            "mean": regime_returns.mean(),
            "std": regime_returns.std(),
            "skew": regime_returns.skew(),
            "kurtosis": regime_returns.kurtosis(),
            "min": regime_returns.min(),
            "q25": regime_returns.quantile(0.25),
            "median": regime_returns.median(),
            "q75": regime_returns.quantile(0.75),
            "max": regime_returns.max(),
            "var_95": regime_returns.quantile(0.05),
            "var_99": regime_returns.quantile(0.01),
        })

    return pd.DataFrame(stats)


def evaluate_model_predictions(
    predictions: pd.Series,
    actual_returns: pd.Series,
    model_name: str = "model",
) -> Dict[str, float]:
    """Comprehensive evaluation of model predictions.

    Args:
        predictions: Predicted regime labels
        actual_returns: Actual returns
        model_name: Model name for logging

    Returns:
        Dictionary of evaluation metrics
    """
    stability = compute_regime_stability(predictions)
    conditional_sharpe = compute_regime_conditional_sharpe(actual_returns, predictions)
    persistence = compute_regime_persistence(predictions)

    metrics = {
        "model_name": model_name,
        "n_predictions": len(predictions.dropna()),
        "n_regimes": len(predictions.dropna().unique()),
        "mean_regime_duration": stability["mean_duration"],
        "regime_stability": stability["stability_ratio"],
        "avg_conditional_sharpe": conditional_sharpe["sharpe_ratio"].mean(),
        "avg_persistence": np.mean(list(persistence.values())),
    }

    logger.info(
        "Model evaluation complete",
        model_name=model_name,
        n_regimes=metrics["n_regimes"],
        mean_duration=metrics["mean_regime_duration"],
    )

    return metrics
