"""Tests for threshold-based regime model."""

import numpy as np
import pandas as pd
import pytest

from regime_detection.models.threshold import (
    ThresholdRegimeModel,
    classify_regime_from_vix,
)
from regime_detection.core.config import ThresholdConfig
from regime_detection.core.types import RegimeLabel


class TestThresholdRegimeModel:
    """Tests for ThresholdRegimeModel class."""

    def test_model_initialization(self):
        """Test model initializes correctly."""
        config = ThresholdConfig(
            vix_risk_off=25,
            vix_crisis=35,
        )
        model = ThresholdRegimeModel(config=config)

        assert model.config.vix_risk_off == 25
        assert model.config.vix_crisis == 35
        assert not model.is_fitted

    def test_deterministic_classification(self):
        """Test that classification is deterministic."""
        model = ThresholdRegimeModel()

        test_data = pd.DataFrame({
            "vix": [15, 20, 28, 40],
        })

        model.fit(test_data)  # No-op but computes transition matrix

        predictions1 = model.predict(test_data)
        predictions2 = model.predict(test_data)

        pd.testing.assert_series_equal(predictions1, predictions2)

    def test_vix_threshold_classification(self):
        """Test VIX-based regime classification."""
        config = ThresholdConfig(
            vix_risk_off=25,
            vix_crisis=35,
        )
        model = ThresholdRegimeModel(config=config)

        test_data = pd.DataFrame({
            "vix": [12, 18, 22, 28, 40],
        })

        model.fit(test_data)
        predictions = model.predict(test_data)

        # VIX 12 -> LOW_VOL (3)
        assert predictions.iloc[0] == 3
        # VIX 40 -> CRISIS (2)
        assert predictions.iloc[4] == 2

    def test_vol_percentile_classification(self):
        """Test volatility percentile classification."""
        model = ThresholdRegimeModel()

        test_data = pd.DataFrame({
            "vix": [18, 18, 18, 18, 18],  # Normal VIX
            "vol_percentile": [10, 30, 50, 85, 95],
        })

        model.fit(test_data)
        predictions = model.predict(test_data)

        # Low percentile -> LOW_VOL
        assert predictions.iloc[0] == 3
        # High percentile -> HIGH_VOL
        assert predictions.iloc[3] == 4

    def test_ma_crossover_classification(self):
        """Test MA crossover classification."""
        model = ThresholdRegimeModel()

        test_data = pd.DataFrame({
            "vix": [20, 20, 20],  # Normal VIX
            "ma_crossover": [1, 0, -1],
        })

        model.fit(test_data)
        predictions = model.predict(test_data)

        # Bullish crossover -> RISK_ON
        assert predictions.iloc[0] == 0
        # Bearish crossover -> RISK_OFF
        assert predictions.iloc[2] == 1

    def test_predict_proba_deterministic(self):
        """Test that predict_proba is deterministic."""
        model = ThresholdRegimeModel()

        test_data = pd.DataFrame({
            "vix": [20, 30, 40],
        })

        model.fit(test_data)
        probabilities = model.predict_proba(test_data)

        # Should have probability 1 for predicted class
        predictions = model.predict(test_data)

        for i, pred in enumerate(predictions):
            assert probabilities.iloc[i, int(pred)] == 1.0

    def test_get_transition_matrix(self):
        """Test transition matrix estimation."""
        model = ThresholdRegimeModel()

        # Create data with regime transitions
        test_data = pd.DataFrame({
            "vix": [15] * 10 + [30] * 10 + [40] * 10,
        })

        model.fit(test_data)
        trans_mat = model.get_transition_matrix()

        assert trans_mat.shape == (6, 6)
        # Rows should sum to 1
        assert np.allclose(trans_mat.sum(axis=1), 1.0, atol=1e-10)

    def test_threshold_summary(self):
        """Test threshold summary output."""
        config = ThresholdConfig(
            vix_risk_off=25,
            vix_crisis=35,
        )
        model = ThresholdRegimeModel(config=config)

        summary = model.get_threshold_summary()

        assert "vix_thresholds" in summary
        assert "regime_mapping" in summary
        assert "crisis" in summary["vix_thresholds"]

    def test_missing_vix_handling(self):
        """Test handling of missing VIX data."""
        model = ThresholdRegimeModel()

        test_data = pd.DataFrame({
            "returns": [0.01, -0.01, 0.02],
            # No VIX column
        })

        model.fit(test_data)
        predictions = model.predict(test_data)

        # Should default to RISK_ON (0)
        assert (predictions == 0).all()


class TestClassifyRegimeFromVIX:
    """Tests for convenience function."""

    def test_crisis_classification(self):
        """Test crisis classification."""
        result = classify_regime_from_vix(40)
        assert result == RegimeLabel.CRISIS

    def test_risk_off_classification(self):
        """Test risk-off classification."""
        result = classify_regime_from_vix(28)
        assert result == RegimeLabel.RISK_OFF

    def test_risk_on_classification(self):
        """Test risk-on classification."""
        result = classify_regime_from_vix(20)
        assert result == RegimeLabel.RISK_ON

    def test_low_vol_classification(self):
        """Test low volatility classification."""
        result = classify_regime_from_vix(12)
        assert result == RegimeLabel.LOW_VOL

    def test_custom_thresholds(self):
        """Test with custom thresholds."""
        custom = {
            "low": 12,
            "normal": 18,
            "elevated": 25,
            "risk_off": 30,
            "crisis": 40,
        }

        result = classify_regime_from_vix(35, thresholds=custom)
        assert result == RegimeLabel.RISK_OFF

        result = classify_regime_from_vix(45, thresholds=custom)
        assert result == RegimeLabel.CRISIS
