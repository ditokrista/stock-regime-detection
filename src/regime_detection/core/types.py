"""Core type definitions for regime detection system."""

from enum import Enum
from typing import NamedTuple, Optional, Dict, Any
from datetime import datetime


class RegimeLabel(Enum):
    """Market regime classification labels."""

    RISK_ON = "RISK_ON"
    RISK_OFF = "RISK_OFF"
    CRISIS = "CRISIS"
    LOW_VOL = "LOW_VOL"
    HIGH_VOL = "HIGH_VOL"
    TRANSITION = "TRANSITION"

    @classmethod
    def from_int(cls, value: int) -> "RegimeLabel":
        """Convert integer state to regime label."""
        mapping = {
            0: cls.RISK_ON,
            1: cls.RISK_OFF,
            2: cls.CRISIS,
            3: cls.LOW_VOL,
            4: cls.HIGH_VOL,
            5: cls.TRANSITION,
        }
        if value not in mapping:
            raise ValueError(f"Unknown regime state: {value}")
        return mapping[value]


class RegimeSignal(NamedTuple):
    """Regime detection signal output."""

    timestamp: datetime
    regime_label: RegimeLabel
    confidence: float
    transition_probs: Dict[RegimeLabel, float]
    model_id: str
    metadata: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert signal to dictionary representation."""
        return {
            "timestamp": self.timestamp.isoformat(),
            "regime_label": self.regime_label.value,
            "confidence": self.confidence,
            "transition_probs": {
                k.value: v for k, v in self.transition_probs.items()
            },
            "model_id": self.model_id,
            "metadata": self.metadata or {},
        }
