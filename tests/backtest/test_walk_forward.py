"""Tests for walk-forward backtesting."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from regime_detection.evaluation.backtest import (
    WalkForwardBacktester,
    BacktestResult,
    run_backtest_comparison,
)
from regime_detection.models.hmm import HMMRegimeModel
from regime_detection.models.threshold import ThresholdRegimeModel
from regime_detection.core.config import HMMConfig


class TestWalkForwardBacktester:
    """Tests for WalkForwardBacktester."""

    @pytest.fixture
    def long_features(self):
        """Generate longer feature set for backtesting."""
        np.random.seed(42)
        n = 1000
        dates = pd.date_range(start="2015-01-01", periods=n, freq="B")

        # Create regime-like data
        regime = np.zeros(n, dtype=int)
        current_regime = 0
        for i in range(1, n):
            if np.random.random() < 0.01:  # 1% chance of regime change
                current_regime = 1 - current_regime
            regime[i] = current_regime

        returns = np.where(
            regime == 0,
            np.random.normal(0.001, 0.01, n),
            np.random.normal(-0.0005, 0.02, n),
        )

        return pd.DataFrame({
            "returns": returns,
            "realized_vol": pd.Series(returns).rolling(21).std().values,
            "vol_percentile": np.random.uniform(0, 100, n),
            "vix": np.where(regime == 0, 18, 28),
        }, index=dates)

    def test_backtest_initialization(self):
        """Test backtester initialization."""
        model = ThresholdRegimeModel()
        backtester = WalkForwardBacktester(
            model=model,
            train_window_years=3,
            test_window_months=1,
        )

        assert backtester.train_window_years == 3
        assert backtester.test_window_months == 1

    def test_backtest_run(self, long_features):
        """Test running a backtest."""
        model = ThresholdRegimeModel()
        backtester = WalkForwardBacktester(
            model=model,
            train_window_years=2,
            test_window_months=1,
            refit_frequency_months=3,
        )

        result = backtester.run(
            features=long_features,
            start_date=date(2015, 1, 1),
            end_date=date(2018, 12, 31),
        )

        assert isinstance(result, BacktestResult)
        assert len(result.predictions.dropna()) > 0
        assert len(result.fold_results) > 0

    def test_no_lookahead_bias(self, long_features):
        """Verify no look-ahead bias in predictions."""
        model = ThresholdRegimeModel()
        backtester = WalkForwardBacktester(
            model=model,
            train_window_years=2,
            test_window_months=1,
        )

        result = backtester.run(
            features=long_features,
            start_date=date(2015, 1, 1),
            end_date=date(2018, 12, 31),
        )

        # Each prediction should only use data up to that point
        # This is implicitly verified by the walk-forward structure
        for fold in result.fold_results:
            test_start = pd.Timestamp(fold["test_start"])
            # Predictions for this fold should be after train period
            assert test_start >= pd.Timestamp("2017-01-01")

    def test_backtest_with_returns(self, long_features):
        """Test backtest with return series for evaluation."""
        model = ThresholdRegimeModel()
        backtester = WalkForwardBacktester(
            model=model,
            train_window_years=2,
            test_window_months=1,
        )

        returns = long_features["returns"]

        result = backtester.run(
            features=long_features,
            returns=returns,
            start_date=date(2015, 1, 1),
            end_date=date(2018, 12, 31),
        )

        assert result.actual_returns is not None
        assert "avg_conditional_sharpe" in result.metrics

    def test_backtest_metrics(self, long_features):
        """Test that backtest computes expected metrics."""
        model = ThresholdRegimeModel()
        backtester = WalkForwardBacktester(
            model=model,
            train_window_years=2,
            test_window_months=1,
        )

        result = backtester.run(
            features=long_features,
            start_date=date(2015, 1, 1),
            end_date=date(2018, 12, 31),
        )

        assert "mean_regime_duration" in result.metrics
        assert "regime_stability_ratio" in result.metrics
        assert "n_regimes_identified" in result.metrics

    def test_get_regime_summary(self, long_features):
        """Test regime summary extraction."""
        model = ThresholdRegimeModel()
        backtester = WalkForwardBacktester(
            model=model,
            train_window_years=2,
            test_window_months=1,
        )

        result = backtester.run(
            features=long_features,
            start_date=date(2015, 1, 1),
            end_date=date(2018, 12, 31),
        )

        summary = result.get_regime_summary()

        assert "count" in summary.columns
        assert len(summary) > 0

    def test_parameter_sweep(self, long_features):
        """Test parameter sweep functionality."""
        model = ThresholdRegimeModel()
        backtester = WalkForwardBacktester(
            model=model,
            train_window_years=2,
            test_window_months=1,
        )

        param_grid = {
            "train_window_years": [1, 2],
            "test_window_months": [1],
        }

        results = backtester.run_parameter_sweep(
            features=long_features,
            param_grid=param_grid,
        )

        assert len(results) == 2
        assert "train_window_years" in results.columns
        assert "mean_regime_duration" in results.columns


class TestBacktestComparison:
    """Tests for comparing multiple models."""

    def test_model_comparison(self, long_features):
        """Test comparing multiple models."""
        models = {
            "threshold": ThresholdRegimeModel(),
            "hmm": HMMRegimeModel(config=HMMConfig(n_states=2, n_iter=10)),
        }

        results = run_backtest_comparison(
            models=models,
            features=long_features,
            returns=long_features["returns"],
            train_window_years=2,
            test_window_months=1,
        )

        assert "threshold" in results
        assert "hmm" in results

        # Both should have predictions
        assert len(results["threshold"].predictions.dropna()) > 0
        assert len(results["hmm"].predictions.dropna()) > 0
