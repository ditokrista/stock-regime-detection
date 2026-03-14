"""Integration tests for the pipeline."""

import pytest
from datetime import date

import pandas as pd
import numpy as np

from regime_detection.pipeline.runner import PipelineRunner, PipelineResult
from regime_detection.models.hmm import HMMRegimeModel
from regime_detection.models.threshold import ThresholdRegimeModel
from regime_detection.core.config import PipelineConfig, HMMConfig


class TestPipelineRunner:
    """Integration tests for PipelineRunner."""

    def test_pipeline_with_mock_data(
        self,
        mock_data_loader,
        sample_config,
        synthetic_features,
    ):
        """Test pipeline execution with mock data loader."""
        # Use threshold model for simplicity
        model = ThresholdRegimeModel()

        runner = PipelineRunner(
            config=sample_config,
            data_loader=mock_data_loader,
            model=model,
        )

        result = runner.run(
            start_date=date(2020, 1, 1),
            end_date=date(2023, 12, 31),
            publish=False,
        )

        assert isinstance(result, PipelineResult)
        assert result.success
        assert result.signal is not None
        assert result.features is not None

    def test_pipeline_generates_signal(
        self,
        mock_data_loader,
        sample_config,
    ):
        """Test that pipeline generates valid signal."""
        model = ThresholdRegimeModel()

        runner = PipelineRunner(
            config=sample_config,
            data_loader=mock_data_loader,
            model=model,
        )

        result = runner.run(publish=False)

        assert result.signal is not None
        assert result.signal.regime_label is not None
        assert 0 <= result.signal.confidence <= 1

    def test_pipeline_handles_missing_data(
        self,
        sample_config,
    ):
        """Test pipeline handling of missing data."""
        from regime_detection.data.loader import BaseDataLoader

        class EmptyDataLoader(BaseDataLoader):
            def get_price_data(self, symbol, start_date, end_date):
                return pd.DataFrame()

            def get_price_data_batch(self, symbols, start_date, end_date):
                return {}

            def get_corporate_actions(self, symbol, start_date, end_date):
                return pd.DataFrame()

        model = ThresholdRegimeModel()
        runner = PipelineRunner(
            config=sample_config,
            data_loader=EmptyDataLoader(),
            model=model,
        )

        result = runner.run(publish=False)

        assert not result.success
        assert result.error is not None

    def test_pipeline_with_hmm_model(
        self,
        mock_data_loader,
        sample_config,
        synthetic_features,
    ):
        """Test pipeline with HMM model."""
        config = HMMConfig(n_states=2, n_iter=10)
        model = HMMRegimeModel(config=config)

        runner = PipelineRunner(
            config=sample_config,
            data_loader=mock_data_loader,
            model=model,
        )

        result = runner.run(publish=False)

        assert result.success
        assert result.probabilities is not None
        assert result.probabilities.shape[1] == 2  # n_states


class TestPipelineComponents:
    """Test individual pipeline components."""

    def test_feature_building(self, mock_data_loader, sample_config):
        """Test feature building step."""
        from regime_detection.data.features import FeatureBuilder

        runner = PipelineRunner(config=sample_config, data_loader=mock_data_loader)
        runner.initialize()

        price_data = runner._ingest_data(
            date(2020, 1, 1),
            date(2023, 12, 31),
        )

        features = runner._build_features(price_data)

        assert features.returns is not None
        assert features.realized_vol is not None

    def test_indicator_computation(self, mock_data_loader, sample_config):
        """Test indicator computation step."""
        runner = PipelineRunner(config=sample_config, data_loader=mock_data_loader)
        runner.initialize()

        price_data = runner._ingest_data(
            date(2020, 1, 1),
            date(2023, 12, 31),
        )
        features = runner._build_features(price_data)
        indicators = runner._compute_indicators(price_data, features)

        assert "returns" in indicators.columns
        assert "realized_vol" in indicators.columns

    def test_model_inference(self, mock_data_loader, sample_config, synthetic_features):
        """Test model inference step."""
        model = ThresholdRegimeModel()
        model.fit(synthetic_features)

        runner = PipelineRunner(
            config=sample_config,
            data_loader=mock_data_loader,
            model=model,
        )
        runner.initialize()

        predictions, probabilities = runner._run_inference(synthetic_features)

        assert len(predictions) == len(synthetic_features)
        assert probabilities.shape[0] == len(synthetic_features)
