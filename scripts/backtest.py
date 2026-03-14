#!/usr/bin/env python
"""CLI entry point for running historical backtests.

Usage:
    python scripts/backtest.py --config config/backtest.yaml
    python scripts/backtest.py --start 2015-01-01 --end 2023-12-31
"""

import argparse
import json
import sys
from datetime import date
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd

from regime_detection.core.config import load_config
from regime_detection.core.logging import configure_root_logger, get_logger
from regime_detection.data.loader import FMPDataLoader
from regime_detection.data.features import FeatureBuilder
from regime_detection.data.universe import Universe
from regime_detection.evaluation.backtest import WalkForwardBacktester, run_backtest_comparison
from regime_detection.evaluation.metrics import evaluate_model_predictions
from regime_detection.models.hmm import HMMRegimeModel
from regime_detection.models.threshold import ThresholdRegimeModel
from regime_detection.models.kmeans_cluster import KMeansRegimeModel

logger = get_logger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="Run regime detection backtest",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--config",
        type=str,
        default="config/backtest.yaml",
        help="Path to backtest configuration",
    )
    parser.add_argument(
        "--start",
        type=str,
        default="2015-01-01",
        help="Backtest start date (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--end",
        type=str,
        default="2024-12-31",
        help="Backtest end date (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="hmm",
        choices=["hmm", "threshold", "kmeans", "all"],
        help="Model type to backtest",
    )
    parser.add_argument(
        "--train-years",
        type=int,
        default=3,
        help="Training window in years",
    )
    parser.add_argument(
        "--test-months",
        type=int,
        default=1,
        help="Test window in months",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output file for results (JSON)",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Log level",
    )

    args = parser.parse_args()

    # Configure logging
    configure_root_logger(level=args.log_level, format_type="text")

    logger.info(
        "Starting backtest",
        start=args.start,
        end=args.end,
        model=args.model,
    )

    # Load data
    logger.info("Loading data...")
    try:
        loader = FMPDataLoader()
        universe = Universe()

        start_date = date.fromisoformat(args.start)
        end_date = date.fromisoformat(args.end)

        price_data = loader.get_price_data_batch(
            symbols=universe.all_symbols[:5],  # Limit for speed
            start_date=start_date,
            end_date=end_date,
        )

        logger.info(f"Loaded data for {len(price_data)} symbols")

    except Exception as e:
        logger.error(f"Failed to load data: {e}")
        logger.info("Using synthetic data for demonstration...")

        # Generate synthetic data
        import numpy as np
        dates = pd.date_range(start=args.start, end=args.end, freq="B")
        n = len(dates)

        price_data = {
            "SPY": pd.DataFrame({
                "close": 100 * np.exp(np.cumsum(np.random.normal(0.0005, 0.015, n))),
                "open": 100 * np.exp(np.cumsum(np.random.normal(0.0005, 0.015, n))),
                "high": 100 * np.exp(np.cumsum(np.random.normal(0.0005, 0.015, n))) * 1.01,
                "low": 100 * np.exp(np.cumsum(np.random.normal(0.0005, 0.015, n))) * 0.99,
                "volume": np.random.uniform(1e6, 1e7, n),
            }, index=dates),
            "TLT": pd.DataFrame({
                "close": 50 * np.exp(np.cumsum(np.random.normal(0.0001, 0.01, n))),
                "open": 50 * np.exp(np.cumsum(np.random.normal(0.0001, 0.01, n))),
                "high": 50 * np.exp(np.cumsum(np.random.normal(0.0001, 0.01, n))) * 1.005,
                "low": 50 * np.exp(np.cumsum(np.random.normal(0.0001, 0.01, n))) * 0.995,
                "volume": np.random.uniform(5e5, 5e6, n),
            }, index=dates),
        }

    # Build features
    logger.info("Building features...")
    feature_builder = FeatureBuilder()
    features = feature_builder.build_features(price_data, benchmark="SPY")

    # Combine features into DataFrame for model
    feature_df = pd.DataFrame({
        "returns": features.returns["SPY"],
        "realized_vol": features.realized_vol["SPY"],
    }).dropna()

    # Add VIX proxy
    feature_df["vix"] = 20 + feature_df["realized_vol"] * 10
    feature_df["vol_percentile"] = feature_df["realized_vol"].rolling(252).rank(pct=True) * 100

    # Run backtest
    returns = features.returns["SPY"]

    if args.model == "all":
        # Compare all models
        logger.info("Running comparison of all models...")

        models = {
            "HMM": HMMRegimeModel(),
            "Threshold": ThresholdRegimeModel(),
            "KMeans": KMeansRegimeModel(),
        }

        results = run_backtest_comparison(
            models=models,
            features=feature_df,
            returns=returns,
            train_window_years=args.train_years,
            test_window_months=args.test_months,
        )

        # Print comparison
        print("\n" + "=" * 60)
        print("MODEL COMPARISON")
        print("=" * 60)

        comparison_data = []
        for name, result in results.items():
            metrics = result.metrics
            comparison_data.append({
                "Model": name,
                "Mean Duration": f"{metrics.get('mean_regime_duration', 0):.1f}",
                "Stability": f"{metrics.get('regime_stability_ratio', 0):.2%}",
                "N Regimes": metrics.get('n_regimes_identified', 0),
                "Avg Sharpe": f"{metrics.get('avg_conditional_sharpe', 0):.2f}",
            })

        comparison_df = pd.DataFrame(comparison_data)
        print(comparison_df.to_string(index=False))

        output_results = {name: result.metrics for name, result in results.items()}

    else:
        # Single model backtest
        logger.info(f"Running backtest for {args.model} model...")

        if args.model == "hmm":
            model = HMMRegimeModel()
        elif args.model == "threshold":
            model = ThresholdRegimeModel()
        elif args.model == "kmeans":
            model = KMeansRegimeModel()

        backtester = WalkForwardBacktester(
            model=model,
            train_window_years=args.train_years,
            test_window_months=args.test_months,
        )

        result = backtester.run(
            features=feature_df,
            returns=returns,
            start_date=start_date,
            end_date=end_date,
        )

        # Print results
        print("\n" + "=" * 60)
        print(f"BACKTEST RESULTS: {args.model.upper()}")
        print("=" * 60)
        print(f"Period: {result.start_date} to {result.end_date}")
        print(f"Number of folds: {len(result.fold_results)}")
        print(f"Total predictions: {len(result.predictions.dropna())}")
        print("\nMetrics:")
        for key, value in result.metrics.items():
            if isinstance(value, float):
                print(f"  {key}: {value:.4f}")
            else:
                print(f"  {key}: {value}")

        print("\nRegime Distribution:")
        print(result.get_regime_summary().to_string())

        output_results = {
            "model": args.model,
            "metrics": result.metrics,
            "regime_summary": result.get_regime_summary().to_dict(),
        }

    # Save results
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w") as f:
            json.dump(output_results, f, indent=2, default=str)

        logger.info(f"Results saved to {args.output}")

    logger.info("Backtest complete")


if __name__ == "__main__":
    main()
