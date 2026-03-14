#!/usr/bin/env python
"""CLI entry point for running the regime detection pipeline.

Usage:
    python scripts/run_pipeline.py --config config/default.yaml
    python scripts/run_pipeline.py --config config/production.yaml --streaming
"""

import argparse
import os
import sys
from datetime import date
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from regime_detection.core.config import load_config
from regime_detection.core.logging import configure_root_logger, get_logger
from regime_detection.pipeline.runner import PipelineRunner
from regime_detection.models.hmm import HMMRegimeModel
from regime_detection.models.markov_switching import MarkovSwitchingModel
from regime_detection.models.kmeans_cluster import KMeansRegimeModel, GMMRegimeModel
from regime_detection.models.threshold import ThresholdRegimeModel
from regime_detection.models.ensemble import EnsembleRegimeModel
from regime_detection.output.publisher import create_publisher

logger = get_logger(__name__)


def create_model(config):
    """Create model based on configuration."""
    model_type = config.model.type

    if model_type == "hmm":
        return HMMRegimeModel(config=config.model.hmm)
    elif model_type == "markov_switching":
        return MarkovSwitchingModel(config=config.model.markov_switching)
    elif model_type == "kmeans":
        return KMeansRegimeModel(config=config.model.kmeans)
    elif model_type == "gmm":
        return GMMRegimeModel()
    elif model_type == "threshold":
        return ThresholdRegimeModel(config=config.model.threshold)
    elif model_type == "ensemble":
        # Create ensemble with multiple models
        ensemble = EnsembleRegimeModel(voting="weighted")
        ensemble.add_model(HMMRegimeModel(config=config.model.hmm), weight=0.4)
        ensemble.add_model(ThresholdRegimeModel(config=config.model.threshold), weight=0.3)
        ensemble.add_model(KMeansRegimeModel(config=config.model.kmeans), weight=0.3)
        return ensemble
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def create_publisher_from_config(config):
    """Create publisher based on configuration."""
    output = config.output

    if output.publisher_type == "kafka":
        return create_publisher(
            "kafka",
            broker=output.kafka_broker,
            topic=output.kafka_topic,
        )
    elif output.publisher_type == "redis":
        return create_publisher(
            "redis",
            url=output.redis_url,
            channel=output.redis_channel,
        )
    elif output.publisher_type == "file":
        return create_publisher(
            "file",
            path=output.file_path,
        )
    else:
        return None


def main():
    parser = argparse.ArgumentParser(
        description="Run regime detection pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to configuration file",
    )
    parser.add_argument(
        "--start-date",
        type=str,
        default=None,
        help="Start date (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--end-date",
        type=str,
        default=None,
        help="End date (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--no-publish",
        action="store_true",
        help="Disable signal publishing",
    )
    parser.add_argument(
        "--streaming",
        action="store_true",
        help="Run in streaming mode",
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=300,
        help="Streaming interval in seconds (default: 300)",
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

    logger.info("Starting regime detection pipeline", config=args.config)

    # Load configuration
    try:
        config = load_config(args.config)
        logger.info("Configuration loaded", model_type=config.model.type)
    except Exception as e:
        logger.error(f"Failed to load configuration: {e}")
        sys.exit(1)

    # Create model
    model = create_model(config)

    # Create publisher
    publisher = None if args.no_publish else create_publisher_from_config(config)

    # Create pipeline runner
    runner = PipelineRunner(
        config=config,
        model=model,
        publisher=publisher,
    )

    # Parse dates
    start_date = None
    end_date = None
    if args.start_date:
        start_date = date.fromisoformat(args.start_date)
    if args.end_date:
        end_date = date.fromisoformat(args.end_date)

    # Run pipeline
    try:
        if args.streaming:
            logger.info("Starting streaming mode", interval=args.interval)
            runner.run_streaming(interval_seconds=args.interval)
        else:
            result = runner.run(
                start_date=start_date,
                end_date=end_date,
                publish=not args.no_publish,
            )

            if result.success:
                logger.info(
                    "Pipeline completed successfully",
                    regime=result.signal.regime_label.value if result.signal else None,
                    confidence=result.signal.confidence if result.signal else None,
                )
                print(f"\nRegime: {result.signal.regime_label.value if result.signal else 'N/A'}")
                print(f"Confidence: {result.signal.confidence:.2%}" if result.signal else "N/A")
            else:
                logger.error("Pipeline failed", error=result.error)
                sys.exit(1)

    except KeyboardInterrupt:
        logger.info("Pipeline stopped by user")
    except Exception as e:
        logger.error(f"Pipeline error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
