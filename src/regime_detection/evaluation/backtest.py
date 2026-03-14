"""Walk-forward backtesting for regime detection models."""

from dataclasses import dataclass, field
from datetime import date
from typing import Dict, List, Optional, Any, Tuple

import numpy as np
import pandas as pd

from regime_detection.core.logging import get_logger
from regime_detection.models.base import BaseRegimeModel
from regime_detection.evaluation.metrics import (
    compute_regime_stability,
    compute_regime_conditional_sharpe,
)

logger = get_logger(__name__)


@dataclass
class BacktestResult:
    """Result of a walk-forward backtest."""

    start_date: date
    end_date: date
    train_window_years: int
    test_window_months: int
    refit_frequency_months: int

    predictions: pd.Series
    probabilities: pd.DataFrame
    actual_returns: Optional[pd.Series] = None

    metrics: Dict[str, float] = field(default_factory=dict)
    fold_results: List[Dict[str, Any]] = field(default_factory=list)

    def get_regime_summary(self) -> pd.DataFrame:
        """Get summary of regime predictions."""
        return self.predictions.value_counts().to_frame("count")

    def get_performance_by_regime(self) -> Optional[pd.DataFrame]:
        """Get performance metrics by regime."""
        if self.actual_returns is None:
            return None

        return compute_regime_conditional_sharpe(
            self.actual_returns,
            self.predictions,
        )


class WalkForwardBacktester:
    """Walk-forward expanding window backtester.

    Implements rigorous backtesting with:
    - Expanding window training
    - No look-ahead bias
    - Periodic model refitting
    """

    def __init__(
        self,
        model: BaseRegimeModel,
        train_window_years: int = 3,
        test_window_months: int = 1,
        refit_frequency_months: int = 3,
        initial_train_years: int = 3,
    ):
        """Initialize backtester.

        Args:
            model: Regime detection model
            train_window_years: Years of training data
            test_window_months: Months to test before refit
            refit_frequency_months: How often to refit
            initial_train_years: Initial training period
        """
        self.model = model
        self.train_window_years = train_window_years
        self.test_window_months = test_window_months
        self.refit_frequency_months = refit_frequency_months
        self.initial_train_years = initial_train_years

    def run(
        self,
        features: pd.DataFrame,
        returns: Optional[pd.Series] = None,
        start_date: Optional[date] = None,
        end_date: Optional[date] = None,
    ) -> BacktestResult:
        """Run walk-forward backtest.

        Args:
            features: Feature DataFrame with date index
            returns: Optional return series for evaluation
            start_date: Backtest start date
            end_date: Backtest end date

        Returns:
            BacktestResult with predictions and metrics
        """
        # Determine date range
        if start_date is None:
            start_date = features.index.min().date()
        if end_date is None:
            end_date = features.index.max().date()

        # Convert to pandas timestamps
        start_ts = pd.Timestamp(start_date)
        end_ts = pd.Timestamp(end_date)

        logger.info(
            "Starting walk-forward backtest",
            start=str(start_date),
            end=str(end_date),
            train_years=self.train_window_years,
            test_months=self.test_window_months,
        )

        # Calculate initial training end
        initial_train_end = start_ts + pd.DateOffset(years=self.initial_train_years)

        if initial_train_end >= end_ts:
            raise ValueError("Not enough data for initial training period")

        # Initialize results storage
        all_predictions = []
        all_probabilities = []
        fold_results = []

        current_test_start = initial_train_end
        last_refit_date = initial_train_end

        # Walk forward
        while current_test_start < end_ts:
            # Determine test period
            test_end = min(
                current_test_start + pd.DateOffset(months=self.test_window_months),
                end_ts,
            )

            # Determine training period
            train_start = start_ts
            train_end = current_test_start

            # Check if refit needed
            months_since_refit = (current_test_start - last_refit_date).days / 30

            if months_since_refit >= self.refit_frequency_months or len(all_predictions) == 0:
                logger.debug(
                    "Fitting model",
                    train_start=str(train_start.date()),
                    train_end=str(train_end.date()),
                )

                # Fit model on training data
                train_features = features.loc[train_start:train_end]

                try:
                    self.model.fit(train_features)
                    last_refit_date = current_test_start
                except Exception as e:
                    logger.error(f"Model fitting failed: {e}")
                    current_test_start = test_end
                    continue

            # Predict on test period
            test_features = features.loc[current_test_start:test_end]

            if len(test_features) == 0:
                current_test_start = test_end
                continue

            try:
                predictions = self.model.predict(test_features)
                probabilities = self.model.predict_proba(test_features)

                all_predictions.append(predictions)
                all_probabilities.append(probabilities)

                # Record fold result
                fold_results.append({
                    "test_start": str(current_test_start.date()),
                    "test_end": str(test_end.date()),
                    "n_test": len(test_features),
                    "regimes_predicted": predictions.dropna().unique().tolist(),
                })

                logger.debug(
                    "Test period complete",
                    test_start=str(current_test_start.date()),
                    test_end=str(test_end.date()),
                    n_obs=len(test_features),
                )

            except Exception as e:
                logger.error(f"Prediction failed: {e}")

            current_test_start = test_end

        # Combine results
        combined_predictions = pd.concat(all_predictions)
        combined_probabilities = pd.concat(all_probabilities)

        # Compute metrics
        metrics = self._compute_metrics(
            combined_predictions,
            combined_probabilities,
            returns,
        )

        result = BacktestResult(
            start_date=start_date,
            end_date=end_date,
            train_window_years=self.train_window_years,
            test_window_months=self.test_window_months,
            refit_frequency_months=self.refit_frequency_months,
            predictions=combined_predictions,
            probabilities=combined_probabilities,
            actual_returns=returns,
            metrics=metrics,
            fold_results=fold_results,
        )

        logger.info(
            "Backtest complete",
            n_predictions=len(combined_predictions),
            n_folds=len(fold_results),
        )

        return result

    def _compute_metrics(
        self,
        predictions: pd.Series,
        probabilities: pd.DataFrame,
        returns: Optional[pd.Series],
    ) -> Dict[str, float]:
        """Compute backtest evaluation metrics."""
        metrics = {}

        # Stability metrics
        stability = compute_regime_stability(predictions)
        metrics["mean_regime_duration"] = stability["mean_duration"]
        metrics["regime_stability_ratio"] = stability["stability_ratio"]
        metrics["n_regime_changes"] = stability["n_regime_changes"]

        # Regime distribution
        regime_counts = predictions.value_counts()
        metrics["n_regimes_identified"] = len(regime_counts)
        metrics["dominant_regime_pct"] = regime_counts.max() / len(predictions.dropna())

        # Average confidence
        metrics["avg_confidence"] = probabilities.max(axis=1).mean()

        # Performance metrics (if returns provided)
        if returns is not None:
            common_idx = predictions.index.intersection(returns.index)
            if len(common_idx) > 0:
                conditional_perf = compute_regime_conditional_sharpe(
                    returns.loc[common_idx],
                    predictions.loc[common_idx],
                )
                metrics["avg_conditional_sharpe"] = conditional_perf["sharpe_ratio"].mean()

        return metrics

    def run_parameter_sweep(
        self,
        features: pd.DataFrame,
        returns: Optional[pd.Series] = None,
        param_grid: Optional[Dict[str, List[Any]]] = None,
    ) -> pd.DataFrame:
        """Run backtest across parameter combinations.

        Args:
            features: Feature DataFrame
            returns: Optional return series
            param_grid: Parameter grid to search

        Returns:
            DataFrame with results for each parameter combination
        """
        if param_grid is None:
            param_grid = {
                "train_window_years": [2, 3, 4],
                "test_window_months": [1, 2, 3],
            }

        from itertools import product

        results = []

        # Generate all combinations
        keys = list(param_grid.keys())
        values = list(param_grid.values())
        combinations = list(product(*values))

        for combo in combinations:
            params = dict(zip(keys, combo))

            logger.info("Running parameter sweep", params=params)

            backtester = WalkForwardBacktester(
                model=self.model,
                **params,
            )

            try:
                result = backtester.run(features, returns)
                results.append({
                    **params,
                    **result.metrics,
                })
            except Exception as e:
                logger.error(f"Parameter sweep failed for {params}: {e}")
                continue

        return pd.DataFrame(results)


def run_backtest_comparison(
    models: Dict[str, BaseRegimeModel],
    features: pd.DataFrame,
    returns: pd.Series,
    **kwargs,
) -> Dict[str, BacktestResult]:
    """Compare multiple models via walk-forward backtest.

    Args:
        models: Dictionary of model name to model instance
        features: Feature DataFrame
        returns: Return series
        **kwargs: Additional arguments for backtester

    Returns:
        Dictionary mapping model name to BacktestResult
    """
    results = {}

    for name, model in models.items():
        logger.info(f"Running backtest for {name}")

        backtester = WalkForwardBacktester(model=model, **kwargs)
        results[name] = backtester.run(features, returns)

    return results
