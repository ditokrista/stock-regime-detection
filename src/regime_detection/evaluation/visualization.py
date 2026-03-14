"""Visualization tools for regime detection evaluation."""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns

from regime_detection.core.types import RegimeLabel
from regime_detection.core.logging import get_logger

logger = get_logger(__name__)

# Color scheme for regimes
REGIME_COLORS = {
    RegimeLabel.RISK_ON: "#2ecc71",      # Green
    RegimeLabel.RISK_OFF: "#e74c3c",     # Red
    RegimeLabel.CRISIS: "#8e44ad",       # Purple
    RegimeLabel.LOW_VOL: "#3498db",      # Blue
    RegimeLabel.HIGH_VOL: "#f39c12",     # Orange
    RegimeLabel.TRANSITION: "#95a5a6",   # Gray
}


def plot_regime_overlay(
    prices: pd.Series,
    regimes: pd.Series,
    title: str = "Price with Regime Overlay",
    figsize: Tuple[int, int] = (14, 6),
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot price series with regime overlay.

    Args:
        prices: Price series
        regimes: Regime labels
        title: Plot title
        figsize: Figure size
        save_path: Optional path to save figure

    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=figsize)

    # Align indices
    common_idx = prices.index.intersection(regimes.index)
    prices = prices.loc[common_idx]
    regimes = regimes.loc[common_idx]

    # Plot price
    ax.plot(prices.index, prices.values, "k-", linewidth=1, label="Price")

    # Add regime backgrounds
    unique_regimes = regimes.dropna().unique()

    for regime in unique_regimes:
        mask = regimes == regime

        # Find contiguous regions
        changes = mask.astype(int).diff().fillna(0)
        starts = mask.index[changes == 1].tolist()
        ends = mask.index[changes == -1].tolist()

        if mask.iloc[0]:
            starts = [mask.index[0]] + starts
        if mask.iloc[-1]:
            ends = ends + [mask.index[-1]]

        # Map regime to color
        if isinstance(regime, int):
            regime_label = RegimeLabel.from_int(regime)
        else:
            regime_label = regime

        color = REGIME_COLORS.get(regime_label, "#cccccc")

        # Shade regions
        for start, end in zip(starts, ends):
            ax.axvspan(start, end, alpha=0.3, color=color, label=str(regime_label))

    # Handle legend duplicates
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(), loc="upper left")

    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel("Price")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    plt.xticks(rotation=45)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved figure to {save_path}")

    return fig


def plot_transition_heatmap(
    transition_matrix: np.ndarray,
    regime_labels: Optional[List[str]] = None,
    title: str = "Regime Transition Probabilities",
    figsize: Tuple[int, int] = (8, 6),
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot transition matrix as heatmap.

    Args:
        transition_matrix: Transition probability matrix
        regime_labels: Optional regime labels
        title: Plot title
        figsize: Figure size
        save_path: Optional save path

    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=figsize)

    n = transition_matrix.shape[0]

    if regime_labels is None:
        regime_labels = [f"Regime {i}" for i in range(n)]

    # Create heatmap
    sns.heatmap(
        transition_matrix,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=regime_labels,
        yticklabels=regime_labels,
        ax=ax,
        vmin=0,
        vmax=1,
    )

    ax.set_title(title)
    ax.set_xlabel("To Regime")
    ax.set_ylabel("From Regime")
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved figure to {save_path}")

    return fig


def plot_feature_importance_by_regime(
    feature_importance: Dict[str, Dict[str, float]],
    figsize: Tuple[int, int] = (12, 8),
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot feature importance across regimes.

    Args:
        feature_importance: Dict mapping regime to feature importance dict
        figsize: Figure size
        save_path: Optional save path

    Returns:
        Matplotlib figure
    """
    # Convert to DataFrame
    df = pd.DataFrame(feature_importance).T

    fig, ax = plt.subplots(figsize=figsize)

    df.plot(kind="bar", ax=ax, width=0.8)

    ax.set_title("Feature Importance by Regime")
    ax.set_xlabel("Regime")
    ax.set_ylabel("Importance")
    ax.legend(title="Feature", bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.xticks(rotation=45)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved figure to {save_path}")

    return fig


def plot_regime_duration_distribution(
    regimes: pd.Series,
    figsize: Tuple[int, int] = (10, 6),
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot distribution of regime durations.

    Args:
        regimes: Regime labels series
        figsize: Figure size
        save_path: Optional save path

    Returns:
        Matplotlib figure
    """
    # Calculate durations
    durations = []
    current_regime = regimes.iloc[0]
    current_duration = 1

    for i in range(1, len(regimes)):
        if regimes.iloc[i] == current_regime:
            current_duration += 1
        else:
            durations.append((current_regime, current_duration))
            current_regime = regimes.iloc[i]
            current_duration = 1

    durations.append((current_regime, current_duration))

    # Create DataFrame
    df = pd.DataFrame(durations, columns=["regime", "duration"])

    fig, ax = plt.subplots(figsize=figsize)

    df.boxplot(column="duration", by="regime", ax=ax)

    ax.set_title("Regime Duration Distribution")
    ax.set_xlabel("Regime")
    ax.set_ylabel("Duration (days)")
    plt.suptitle("")  # Remove default title
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved figure to {save_path}")

    return fig


def plot_regime_probability_evolution(
    probabilities: pd.DataFrame,
    regime_labels: Optional[List[str]] = None,
    figsize: Tuple[int, int] = (14, 6),
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot evolution of regime probabilities over time.

    Args:
        probabilities: DataFrame of regime probabilities
        regime_labels: Optional regime labels
        figsize: Figure size
        save_path: Optional save path

    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=figsize)

    n_regimes = probabilities.shape[1]

    if regime_labels is None:
        regime_labels = [f"Regime {i}" for i in range(n_regimes)]

    # Stacked area plot
    colors = plt.cm.tab10(np.linspace(0, 1, n_regimes))

    ax.stackplot(
        probabilities.index,
        *[probabilities.iloc[:, i].values for i in range(n_regimes)],
        labels=regime_labels,
        colors=colors,
        alpha=0.7,
    )

    ax.set_title("Regime Probability Evolution")
    ax.set_xlabel("Date")
    ax.set_ylabel("Probability")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1))
    ax.set_ylim(0, 1)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    plt.xticks(rotation=45)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved figure to {save_path}")

    return fig


def plot_model_comparison(
    results: Dict[str, Dict[str, float]],
    metric: str = "avg_conditional_sharpe",
    figsize: Tuple[int, int] = (10, 6),
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Compare models on a specific metric.

    Args:
        results: Dictionary mapping model name to metrics dict
        metric: Metric to compare
        figsize: Figure size
        save_path: Optional save path

    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=figsize)

    models = list(results.keys())
    values = [results[m].get(metric, 0) for m in models]

    bars = ax.bar(models, values, color=plt.cm.viridis(np.linspace(0, 1, len(models))))

    ax.set_title(f"Model Comparison: {metric}")
    ax.set_xlabel("Model")
    ax.set_ylabel(metric)

    # Add value labels
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{val:.3f}",
            ha="center",
            va="bottom",
        )

    plt.xticks(rotation=45)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved figure to {save_path}")

    return fig
