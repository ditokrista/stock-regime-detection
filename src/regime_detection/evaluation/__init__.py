"""Evaluation and backtesting module."""

from regime_detection.evaluation.metrics import (
    compute_regime_stability,
    compute_transition_frequency,
    compute_model_concordance,
    compute_regime_conditional_sharpe,
)
from regime_detection.evaluation.backtest import WalkForwardBacktester, BacktestResult
from regime_detection.evaluation.visualization import (
    plot_regime_overlay,
    plot_transition_heatmap,
    plot_feature_importance_by_regime,
)

__all__ = [
    # Metrics
    "compute_regime_stability",
    "compute_transition_frequency",
    "compute_model_concordance",
    "compute_regime_conditional_sharpe",
    # Backtest
    "WalkForwardBacktester",
    "BacktestResult",
    # Visualization
    "plot_regime_overlay",
    "plot_transition_heatmap",
    "plot_feature_importance_by_regime",
]
