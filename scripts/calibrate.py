#!/usr/bin/env python
"""CLI entry point for model calibration and hyperparameter tuning.

Usage:
    python scripts/calibrate.py --model hmm --n-trials 50
    python scripts/calibrate.py --model hmm --method grid
"""

import argparse
import json
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd

from regime_detection.core.logging import configure_root_logger, get_logger
from regime_detection.models.hmm import HMMRegimeModel
from regime_detection.models.kmeans_cluster import KMeansRegimeModel
from regime_detection.evaluation.backtest import WalkForwardBacktester

logger = get_logger(__name__)


def generate_synthetic_data(start_date, end_date):
    """Generate synthetic data for calibration."""
    dates = pd.date_range(start=start_date, end=end_date, freq="B")
    n = len(dates)

    np.random.seed(42)

    return pd.DataFrame({
        "returns": np.random.normal(0.0005, 0.015, n),
        "realized_vol": np.random.uniform(0.1, 0.3, n),
        "vol_percentile": np.random.uniform(0, 100, n),
        "vix": np.random.uniform(12, 30, n),
    }, index=dates)


def calibrate_hmm_optuna(features, n_trials=50):
    """Calibrate HMM using Optuna."""
    try:
        import optuna
    except ImportError:
        logger.error("optuna package required for Optuna optimization")
        return None

    def objective(trial):
        n_states = trial.suggest_int("n_states", 2, 5)
        covariance_type = trial.suggest_categorical(
            "covariance_type", ["full", "diag", "spherical"]
        )

        model = HMMRegimeModel()
        model.config.n_states = n_states
        model.config.covariance_type = covariance_type
        model.config.n_iter = 50  # Faster for tuning

        backtester = WalkForwardBacktester(
            model=model,
            train_window_years=2,
            test_window_months=1,
        )

        try:
            result = backtester.run(features=features)
            return result.metrics.get("regime_stability_ratio", 0)
        except Exception:
            return 0

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    return study.best_params


def calibrate_hmm_grid(features):
    """Calibrate HMM using grid search."""
    param_grid = {
        "n_states": [2, 3, 4],
        "covariance_type": ["full", "diag"],
    }

    best_score = -np.inf
    best_params = None

    results = []

    for n_states in param_grid["n_states"]:
        for cov_type in param_grid["covariance_type"]:
            logger.info(f"Testing n_states={n_states}, covariance_type={cov_type}")

            model = HMMRegimeModel()
            model.config.n_states = n_states
            model.config.covariance_type = cov_type
            model.config.n_iter = 50

            backtester = WalkForwardBacktester(
                model=model,
                train_window_years=2,
                test_window_months=1,
            )

            try:
                result = backtester.run(features=features)
                score = result.metrics.get("regime_stability_ratio", 0)

                results.append({
                    "n_states": n_states,
                    "covariance_type": cov_type,
                    "score": score,
                })

                if score > best_score:
                    best_score = score
                    best_params = {
                        "n_states": n_states,
                        "covariance_type": cov_type,
                    }

            except Exception as e:
                logger.warning(f"Failed for {n_states}, {cov_type}: {e}")

    return best_params, pd.DataFrame(results)


def calibrate_kmeans_grid(features):
    """Calibrate K-Means using grid search."""
    param_grid = {
        "n_clusters": [2, 3, 4, 5, 6],
    }

    best_score = -np.inf
    best_params = None

    results = []

    for n_clusters in param_grid["n_clusters"]:
        logger.info(f"Testing n_clusters={n_clusters}")

        model = KMeansRegimeModel()
        model.n_clusters = n_clusters

        backtester = WalkForwardBacktester(
            model=model,
            train_window_years=2,
            test_window_months=1,
        )

        try:
            result = backtester.run(features=features)
            score = result.metrics.get("regime_stability_ratio", 0)

            results.append({
                "n_clusters": n_clusters,
                "score": score,
            })

            if score > best_score:
                best_score = score
                best_params = {"n_clusters": n_clusters}

        except Exception as e:
            logger.warning(f"Failed for n_clusters={n_clusters}: {e}")

    return best_params, pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser(
        description="Calibrate regime detection models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--model",
        type=str,
        default="hmm",
        choices=["hmm", "kmeans"],
        help="Model to calibrate",
    )
    parser.add_argument(
        "--method",
        type=str,
        default="grid",
        choices=["grid", "optuna"],
        help="Calibration method",
    )
    parser.add_argument(
        "--n-trials",
        type=int,
        default=50,
        help="Number of Optuna trials",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output file for results",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        help="Log level",
    )

    args = parser.parse_args()

    # Configure logging
    configure_root_logger(level=args.log_level, format_type="text")

    logger.info(
        "Starting calibration",
        model=args.model,
        method=args.method,
    )

    # Generate synthetic data for calibration
    logger.info("Generating calibration data...")
    features = generate_synthetic_data("2015-01-01", "2023-12-31")

    # Run calibration
    if args.model == "hmm":
        if args.method == "optuna":
            best_params = calibrate_hmm_optuna(features, n_trials=args.n_trials)
            results_df = None
        else:
            best_params, results_df = calibrate_hmm_grid(features)

    elif args.model == "kmeans":
        best_params, results_df = calibrate_kmeans_grid(features)

    # Print results
    print("\n" + "=" * 60)
    print(f"CALIBRATION RESULTS: {args.model.upper()}")
    print("=" * 60)
    print("\nBest Parameters:")
    for key, value in best_params.items():
        print(f"  {key}: {value}")

    if results_df is not None:
        print("\nAll Results:")
        print(results_df.to_string(index=False))

    # Save results
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        output_data = {
            "model": args.model,
            "method": args.method,
            "best_params": best_params,
        }

        if results_df is not None:
            output_data["all_results"] = results_df.to_dict("records")

        with open(output_path, "w") as f:
            json.dump(output_data, f, indent=2)

        logger.info(f"Results saved to {args.output}")

    logger.info("Calibration complete")


if __name__ == "__main__":
    main()
