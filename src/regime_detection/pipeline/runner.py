"""Pipeline runner for regime detection."""

from dataclasses import dataclass, field
from datetime import datetime, date
from typing import Dict, List, Optional, Any

import pandas as pd
import numpy as np

from regime_detection.core.config import PipelineConfig
from regime_detection.core.types import RegimeSignal, RegimeLabel
from regime_detection.core.exceptions import RegimeDetectionError
from regime_detection.core.logging import get_logger
from regime_detection.data.loader import BaseDataLoader, FMPDataLoader
from regime_detection.data.features import FeatureBuilder, FeatureSet
from regime_detection.data.universe import Universe
from regime_detection.models.base import BaseRegimeModel
from regime_detection.output.publisher import BasePublisher
from regime_detection.output.schema import RegimeSignalPayload

logger = get_logger(__name__)


@dataclass
class PipelineResult:
    """Result of a pipeline run."""

    timestamp: datetime
    signal: Optional[RegimeSignal]
    features: Optional[FeatureSet]
    raw_predictions: Optional[pd.Series]
    probabilities: Optional[pd.DataFrame]
    metadata: Dict[str, Any] = field(default_factory=dict)
    success: bool = True
    error: Optional[str] = None


class PipelineRunner:
    """Orchestrates the regime detection pipeline.

    Pipeline steps:
    1. Data ingestion
    2. Feature building
    3. Indicator computation
    4. Model inference
    5. Signal publishing
    """

    def __init__(
        self,
        config: PipelineConfig,
        data_loader: Optional[BaseDataLoader] = None,
        model: Optional[BaseRegimeModel] = None,
        publisher: Optional[BasePublisher] = None,
    ):
        """Initialize pipeline runner.

        Args:
            config: Pipeline configuration
            data_loader: Data loader instance
            model: Regime model instance
            publisher: Signal publisher instance
        """
        self.config = config
        self.data_loader = data_loader
        self.model = model
        self.publisher = publisher

        self.feature_builder = FeatureBuilder(config.features)
        self.universe = Universe.from_config(config.universe.__dict__)

        self._is_initialized = False

    def initialize(self) -> None:
        """Initialize pipeline components."""
        if self.data_loader is None:
            self.data_loader = FMPDataLoader()

        logger.info(
            "Pipeline initialized",
            model_type=self.config.model.type,
            universe_size=len(self.universe.all_symbols),
        )

        self._is_initialized = True

    def run(
        self,
        start_date: Optional[date] = None,
        end_date: Optional[date] = None,
        publish: bool = True,
    ) -> PipelineResult:
        """Run the complete pipeline.

        Args:
            start_date: Start date for data
            end_date: End date for data
            publish: Whether to publish signal

        Returns:
            PipelineResult with signal and metadata
        """
        if not self._is_initialized:
            self.initialize()

        timestamp = datetime.now()
        logger.info("Starting pipeline run", timestamp=timestamp.isoformat())

        try:
            # Step 1: Ingest data
            logger.debug("Step 1: Ingesting data")
            price_data = self._ingest_data(start_date, end_date)

            # Step 2: Build features
            logger.debug("Step 2: Building features")
            features = self._build_features(price_data)

            # Step 3: Compute indicators
            logger.debug("Step 3: Computing indicators")
            indicator_data = self._compute_indicators(price_data, features)

            # Step 4: Model inference
            logger.debug("Step 4: Running model inference")
            predictions, probabilities = self._run_inference(indicator_data)

            # Step 5: Generate signal
            logger.debug("Step 5: Generating signal")
            signal = self._generate_signal(predictions, probabilities, timestamp)

            # Step 6: Publish (optional)
            if publish and self.publisher and signal:
                logger.debug("Step 6: Publishing signal")
                self._publish_signal(signal)

            logger.info(
                "Pipeline run complete",
                regime=signal.regime_label.value if signal else None,
                confidence=signal.confidence if signal else None,
            )

            return PipelineResult(
                timestamp=timestamp,
                signal=signal,
                features=features,
                raw_predictions=predictions,
                probabilities=probabilities,
                metadata={
                    "start_date": str(start_date),
                    "end_date": str(end_date),
                    "n_symbols": len(price_data),
                },
                success=True,
            )

        except Exception as e:
            logger.error(f"Pipeline run failed: {e}")
            return PipelineResult(
                timestamp=timestamp,
                signal=None,
                features=None,
                raw_predictions=None,
                probabilities=None,
                success=False,
                error=str(e),
            )

    def run_streaming(
        self,
        callback: Optional[callable] = None,
        interval_seconds: int = 300,
    ) -> None:
        """Run pipeline in streaming mode.

        Args:
            callback: Optional callback for each result
            interval_seconds: Interval between runs
        """
        import time

        logger.info("Starting streaming mode", interval=interval_seconds)

        while True:
            try:
                result = self.run(publish=True)

                if callback:
                    callback(result)

                time.sleep(interval_seconds)

            except KeyboardInterrupt:
                logger.info("Streaming mode stopped by user")
                break
            except Exception as e:
                logger.error(f"Streaming error: {e}")
                time.sleep(60)  # Wait before retry

    def _ingest_data(
        self,
        start_date: Optional[date],
        end_date: Optional[date],
    ) -> Dict[str, pd.DataFrame]:
        """Ingest price data for universe."""
        if end_date is None:
            end_date = date.today()
        if start_date is None:
            start_date = date(end_date.year - 3, end_date.month, end_date.day)

        logger.info(
            "Ingesting data",
            start=str(start_date),
            end=str(end_date),
            n_symbols=len(self.universe.all_symbols),
        )

        price_data = self.data_loader.get_price_data_batch(
            symbols=self.universe.all_symbols,
            start_date=start_date,
            end_date=end_date,
        )

        if not price_data:
            raise RegimeDetectionError("No data retrieved from data source")

        return price_data

    def _build_features(
        self,
        price_data: Dict[str, pd.DataFrame],
    ) -> FeatureSet:
        """Build features from price data."""
        return self.feature_builder.build_features(
            price_data=price_data,
            benchmark=self.universe.benchmark,
        )

    def _compute_indicators(
        self,
        price_data: Dict[str, pd.DataFrame],
        features: FeatureSet,
    ) -> pd.DataFrame:
        """Compute additional indicators for model input."""
        from regime_detection.indicators.volatility import (
            compute_realized_vol,
            compute_vol_percentile,
        )
        from regime_detection.indicators.trend import compute_ma_slope

        # Get benchmark data
        benchmark_data = price_data.get(self.universe.benchmark)
        if benchmark_data is None:
            raise RegimeDetectionError(f"No data for benchmark {self.universe.benchmark}")

        # Build indicator DataFrame
        indicators = pd.DataFrame(index=features.returns.index)

        # Returns
        indicators["returns"] = features.returns[self.universe.benchmark]

        # Realized volatility
        indicators["realized_vol"] = compute_realized_vol(
            features.returns[self.universe.benchmark],
            window=self.config.features.vol_window,
        )

        # Volatility percentile
        indicators["vol_percentile"] = compute_vol_percentile(
            indicators["realized_vol"],
            lookback=self.config.features.zscore_window,
        )

        # MA slope
        ma_data = compute_ma_slope(
            benchmark_data["close"],
            short_window=50,
            long_window=200,
        )
        indicators["ma_crossover"] = ma_data["crossover_signal"]

        # VIX (if available)
        if "VIX" in price_data:
            indicators["vix"] = price_data["VIX"]["close"]

        # Average correlation
        if len(features.correlations) > 0:
            indicators["avg_correlation"] = features.correlations["avg_pairwise_correlation"]

        return indicators

    def _run_inference(
        self,
        indicators: pd.DataFrame,
    ) -> tuple[pd.Series, pd.DataFrame]:
        """Run model inference on indicators."""
        if self.model is None:
            raise RegimeDetectionError("No model configured for pipeline")

        if not self.model.is_fitted:
            # Fit model on historical data
            logger.info("Fitting model on historical data")
            self.model.fit(indicators)

        predictions = self.model.predict(indicators)
        probabilities = self.model.predict_proba(indicators)

        return predictions, probabilities

    def _generate_signal(
        self,
        predictions: pd.Series,
        probabilities: pd.DataFrame,
        timestamp: datetime,
    ) -> Optional[RegimeSignal]:
        """Generate regime signal from predictions."""
        if predictions.empty or probabilities.empty:
            return None

        # Use latest prediction
        latest_pred = predictions.iloc[-1]
        latest_proba = probabilities.iloc[-1]

        # Map to RegimeLabel
        regime_mapping = {
            0: RegimeLabel.RISK_ON,
            1: RegimeLabel.RISK_OFF,
            2: RegimeLabel.CRISIS,
            3: RegimeLabel.LOW_VOL,
            4: RegimeLabel.HIGH_VOL,
            5: RegimeLabel.TRANSITION,
        }

        label = regime_mapping.get(int(latest_pred), RegimeLabel.TRANSITION)

        # Build transition probabilities
        transition_matrix = self.model.get_transition_matrix()
        transition_probs = {}
        for i, regime in regime_mapping.items():
            if i < transition_matrix.shape[0]:
                transition_probs[regime] = transition_matrix[int(latest_pred), i]

        return RegimeSignal(
            timestamp=timestamp,
            regime_label=label,
            confidence=float(latest_proba.max()),
            transition_probs=transition_probs,
            model_id=self.model.model_id,
            metadata={"state": int(latest_pred)},
        )

    def _publish_signal(self, signal: RegimeSignal) -> None:
        """Publish signal via configured publisher."""
        if self.publisher is None:
            logger.warning("No publisher configured")
            return

        payload = RegimeSignalPayload.from_signal(signal)
        self.publisher.publish(payload)
