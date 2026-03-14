"""Tests for Pydantic schemas."""

from datetime import datetime

import pytest
from pydantic import ValidationError

from regime_detection.output.schema import (
    RegimeSignalPayload,
    RegimeTransitionProbs,
    TradeSizingInput,
)
from regime_detection.core.types import RegimeLabel, RegimeSignal


class TestRegimeTransitionProbs:
    """Tests for RegimeTransitionProbs schema."""

    def test_valid_probabilities(self):
        """Test valid probability values."""
        probs = RegimeTransitionProbs(
            risk_on=0.5,
            risk_off=0.3,
            crisis=0.2,
        )

        assert probs.risk_on == 0.5
        assert probs.risk_off == 0.3
        assert probs.crisis == 0.2

    def test_invalid_probability(self):
        """Test that invalid probabilities raise error."""
        with pytest.raises(ValidationError):
            RegimeTransitionProbs(
                risk_on=1.5,  # Invalid
                risk_off=0.3,
                crisis=0.2,
            )

    def test_negative_probability(self):
        """Test that negative probabilities raise error."""
        with pytest.raises(ValidationError):
            RegimeTransitionProbs(
                risk_on=-0.1,
                risk_off=0.3,
                crisis=0.2,
            )


class TestRegimeSignalPayload:
    """Tests for RegimeSignalPayload schema."""

    def test_valid_payload(self):
        """Test creating valid payload."""
        payload = RegimeSignalPayload(
            timestamp=datetime(2024, 1, 15, 16, 0, 0),
            regime_label="RISK_ON",
            confidence=0.85,
            model_id="test_model",
            transition_probs=RegimeTransitionProbs(
                risk_on=0.7,
                risk_off=0.2,
                crisis=0.1,
            ),
        )

        assert payload.regime_label == "RISK_ON"
        assert payload.confidence == 0.85

    def test_invalid_regime_label(self):
        """Test that invalid regime label raises error."""
        with pytest.raises(ValidationError):
            RegimeSignalPayload(
                timestamp=datetime(2024, 1, 15, 16, 0, 0),
                regime_label="INVALID_REGIME",
                confidence=0.85,
                model_id="test_model",
                transition_probs=RegimeTransitionProbs(),
            )

    def test_invalid_confidence(self):
        """Test that invalid confidence raises error."""
        with pytest.raises(ValidationError):
            RegimeSignalPayload(
                timestamp=datetime(2024, 1, 15, 16, 0, 0),
                regime_label="RISK_ON",
                confidence=1.5,  # Invalid
                model_id="test_model",
                transition_probs=RegimeTransitionProbs(),
            )

    def test_from_signal(self, sample_signal):
        """Test creating payload from RegimeSignal."""
        payload = RegimeSignalPayload.from_signal(sample_signal)

        assert payload.regime_label == "RISK_ON"
        assert payload.confidence == 0.85
        assert payload.model_id == "test_model_001"
        assert payload.signal_quality == "HIGH"  # confidence >= 0.8

    def test_signal_quality_assessment(self):
        """Test signal quality assessment based on confidence."""
        # High quality
        payload = RegimeSignalPayload(
            timestamp=datetime.now(),
            regime_label="RISK_ON",
            confidence=0.9,
            model_id="test",
            transition_probs=RegimeTransitionProbs(),
        )
        assert payload.signal_quality == "HIGH"

        # Medium quality
        payload = RegimeSignalPayload(
            timestamp=datetime.now(),
            regime_label="RISK_ON",
            confidence=0.7,
            model_id="test",
            transition_probs=RegimeTransitionProbs(),
        )
        assert payload.signal_quality == "MEDIUM"

        # Low quality
        payload = RegimeSignalPayload(
            timestamp=datetime.now(),
            regime_label="RISK_ON",
            confidence=0.4,
            model_id="test",
            transition_probs=RegimeTransitionProbs(),
        )
        assert payload.signal_quality == "LOW"

    def test_to_json(self):
        """Test JSON serialization."""
        payload = RegimeSignalPayload(
            timestamp=datetime(2024, 1, 15, 16, 0, 0),
            regime_label="RISK_ON",
            confidence=0.85,
            model_id="test_model",
            transition_probs=RegimeTransitionProbs(
                risk_on=0.7,
                risk_off=0.2,
                crisis=0.1,
            ),
        )

        json_str = payload.to_json()

        assert isinstance(json_str, str)
        assert "RISK_ON" in json_str
        assert "0.85" in json_str

    def test_to_dict(self):
        """Test dictionary conversion."""
        payload = RegimeSignalPayload(
            timestamp=datetime(2024, 1, 15, 16, 0, 0),
            regime_label="RISK_ON",
            confidence=0.85,
            model_id="test_model",
            transition_probs=RegimeTransitionProbs(),
        )

        d = payload.to_dict()

        assert isinstance(d, dict)
        assert d["regime_label"] == "RISK_ON"


class TestTradeSizingInput:
    """Tests for TradeSizingInput schema."""

    def test_valid_input(self):
        """Test valid trade sizing input."""
        input_data = TradeSizingInput(
            timestamp=datetime.now(),
            regime="RISK_ON",
            position_scale_factor=1.0,
            vol_target_multiplier=1.0,
            max_exposure_cap=1.0,
            confidence=0.85,
        )

        assert input_data.position_scale_factor == 1.0

    def test_invalid_position_scale(self):
        """Test that invalid position scale raises error."""
        with pytest.raises(ValidationError):
            TradeSizingInput(
                timestamp=datetime.now(),
                regime="RISK_ON",
                position_scale_factor=3.0,  # Invalid (> 2)
                vol_target_multiplier=1.0,
                max_exposure_cap=1.0,
                confidence=0.85,
            )

    def test_invalid_exposure_cap(self):
        """Test that invalid exposure cap raises error."""
        with pytest.raises(ValidationError):
            TradeSizingInput(
                timestamp=datetime.now(),
                regime="RISK_ON",
                position_scale_factor=1.0,
                vol_target_multiplier=1.0,
                max_exposure_cap=1.5,  # Invalid (> 1)
                confidence=0.85,
            )
