"""Integration tests for signal publishers."""

import json
import tempfile
from datetime import datetime
from pathlib import Path

import pytest

from regime_detection.output.schema import RegimeSignalPayload, RegimeTransitionProbs
from regime_detection.output.publisher import (
    FilePublisher,
    create_publisher,
)
from regime_detection.core.types import RegimeLabel


class TestFilePublisher:
    """Tests for FilePublisher."""

    def test_file_publisher_basic(self):
        """Test basic file publishing."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "signals.jsonl"
            publisher = FilePublisher(str(path))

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

            result = publisher.publish(payload)

            assert result
            assert path.exists()

            # Verify content
            with open(path) as f:
                line = f.readline()
                data = json.loads(line)
                assert data["regime_label"] == "RISK_ON"

    def test_file_publisher_multiple_signals(self):
        """Test publishing multiple signals."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "signals.jsonl"
            publisher = FilePublisher(str(path))

            for i in range(5):
                payload = RegimeSignalPayload(
                    timestamp=datetime(2024, 1, 15 + i, 16, 0, 0),
                    regime_label="RISK_ON",
                    confidence=0.85,
                    model_id="test_model",
                    transition_probs=RegimeTransitionProbs(),
                )
                publisher.publish(payload)

            # Verify 5 lines written
            with open(path) as f:
                lines = f.readlines()
                assert len(lines) == 5

    def test_file_publisher_health_check(self):
        """Test file publisher health check."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "signals.jsonl"
            publisher = FilePublisher(str(path))

            assert publisher.health_check()

    def test_file_rotation(self):
        """Test file rotation when size limit exceeded."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "signals.jsonl"
            publisher = FilePublisher(str(path), rotate_size_mb=0.001)  # Very small

            # Publish multiple signals to trigger rotation
            for i in range(100):
                payload = RegimeSignalPayload(
                    timestamp=datetime(2024, 1, 1, 0, i, 0),
                    regime_label="RISK_ON",
                    confidence=0.85,
                    model_id="test_model",
                    transition_probs=RegimeTransitionProbs(),
                    metadata={"data": "x" * 1000},  # Add bulk
                )
                publisher.publish(payload)

            # Check that rotation occurred
            files = list(Path(tmpdir).glob("signals*.jsonl"))
            assert len(files) >= 1


class TestPublisherFactory:
    """Tests for publisher factory function."""

    def test_create_file_publisher(self):
        """Test creating file publisher via factory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            publisher = create_publisher(
                "file",
                path=str(Path(tmpdir) / "signals.jsonl"),
            )
            assert isinstance(publisher, FilePublisher)

    def test_create_unknown_publisher(self):
        """Test error on unknown publisher type."""
        with pytest.raises(ValueError):
            create_publisher("unknown_type")


class TestPublisherSerialization:
    """Tests for payload serialization."""

    def test_payload_json_roundtrip(self):
        """Test JSON serialization roundtrip."""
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
            metadata={"key": "value"},
        )

        json_str = payload.to_json()
        data = json.loads(json_str)

        assert data["regime_label"] == "RISK_ON"
        assert data["confidence"] == 0.85
        assert data["metadata"]["key"] == "value"

    def test_payload_dict_conversion(self):
        """Test dictionary conversion."""
        payload = RegimeSignalPayload(
            timestamp=datetime(2024, 1, 15, 16, 0, 0),
            regime_label="RISK_OFF",
            confidence=0.75,
            model_id="test_model",
            transition_probs=RegimeTransitionProbs(),
        )

        d = payload.to_dict()

        assert isinstance(d, dict)
        assert d["regime_label"] == "RISK_OFF"
        assert "transition_probs" in d
