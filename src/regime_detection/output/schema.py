"""Pydantic schemas for regime signal output."""

from datetime import datetime
from typing import Dict, List, Optional, Any

from pydantic import BaseModel, Field, field_validator

from regime_detection.core.types import RegimeLabel, RegimeSignal


class RegimeTransitionProbs(BaseModel):
    """Transition probabilities to other regimes."""

    risk_on: float = Field(ge=0, le=1, description="Probability of RISK_ON")
    risk_off: float = Field(ge=0, le=1, description="Probability of RISK_OFF")
    crisis: float = Field(ge=0, le=1, description="Probability of CRISIS")
    low_vol: float = Field(default=0.0, ge=0, le=1, description="Probability of LOW_VOL")
    high_vol: float = Field(default=0.0, ge=0, le=1, description="Probability of HIGH_VOL")
    transition: float = Field(default=0.0, ge=0, le=1, description="Probability of TRANSITION")

    @field_validator("risk_on", "risk_off", "crisis", "low_vol", "high_vol", "transition")
    @classmethod
    def validate_probability(cls, v: float) -> float:
        """Ensure probability is between 0 and 1."""
        if not 0 <= v <= 1:
            raise ValueError(f"Probability must be between 0 and 1, got {v}")
        return v


class RegimeSignalPayload(BaseModel):
    """Standard regime signal payload for publishing.

    This schema defines the contract between the regime detection system
    and downstream consumers (trade-sizing engine, risk management, etc.)
    """

    # Required fields
    timestamp: datetime = Field(description="Signal timestamp (UTC)")
    regime_label: str = Field(description="Current regime label")
    confidence: float = Field(ge=0, le=1, description="Model confidence (0-1)")
    model_id: str = Field(description="Unique identifier for the model")

    # Transition probabilities
    transition_probs: RegimeTransitionProbs = Field(
        description="Probabilities of transitioning to other regimes"
    )

    # Optional metadata
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Additional metadata (model version, features, etc.)"
    )

    # Signal quality indicators
    signal_quality: Optional[str] = Field(
        default=None,
        description="Signal quality assessment (HIGH, MEDIUM, LOW)"
    )
    model_agreement: Optional[float] = Field(
        default=None,
        ge=0,
        le=1,
        description="Agreement score across ensemble models"
    )

    # Timing information
    data_as_of: Optional[datetime] = Field(
        default=None,
        description="Timestamp of the data used to generate signal"
    )
    next_update: Optional[datetime] = Field(
        default=None,
        description="Expected time of next signal update"
    )

    @field_validator("regime_label")
    @classmethod
    def validate_regime_label(cls, v: str) -> str:
        """Validate regime label is valid."""
        valid_labels = [r.value for r in RegimeLabel]
        if v not in valid_labels:
            raise ValueError(f"Invalid regime label: {v}. Must be one of {valid_labels}")
        return v

    @classmethod
    def from_signal(cls, signal: RegimeSignal) -> "RegimeSignalPayload":
        """Create payload from RegimeSignal.

        Args:
            signal: RegimeSignal instance

        Returns:
            RegimeSignalPayload instance
        """
        # Build transition probabilities
        trans_probs = RegimeTransitionProbs(
            risk_on=signal.transition_probs.get(RegimeLabel.RISK_ON, 0.0),
            risk_off=signal.transition_probs.get(RegimeLabel.RISK_OFF, 0.0),
            crisis=signal.transition_probs.get(RegimeLabel.CRISIS, 0.0),
            low_vol=signal.transition_probs.get(RegimeLabel.LOW_VOL, 0.0),
            high_vol=signal.transition_probs.get(RegimeLabel.HIGH_VOL, 0.0),
            transition=signal.transition_probs.get(RegimeLabel.TRANSITION, 0.0),
        )

        # Assess signal quality based on confidence
        if signal.confidence >= 0.8:
            signal_quality = "HIGH"
        elif signal.confidence >= 0.6:
            signal_quality = "MEDIUM"
        else:
            signal_quality = "LOW"

        return cls(
            timestamp=signal.timestamp,
            regime_label=signal.regime_label.value,
            confidence=signal.confidence,
            model_id=signal.model_id,
            transition_probs=trans_probs,
            metadata=signal.metadata or {},
            signal_quality=signal_quality,
        )

    def to_json(self) -> str:
        """Serialize to JSON string."""
        return self.model_dump_json()

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return self.model_dump()


class TradeSizingInput(BaseModel):
    """Input schema for trade-sizing engine.

    Derived from RegimeSignalPayload, formatted for the
    downstream trade-sizing system.
    """

    timestamp: datetime
    regime: str
    position_scale_factor: float = Field(
        ge=0,
        le=2,
        description="Multiplier for position size (0-2)"
    )
    vol_target_multiplier: float = Field(
        ge=0.5,
        le=2,
        description="Multiplier for volatility target"
    )
    max_exposure_cap: float = Field(
        ge=0,
        le=1,
        description="Maximum portfolio exposure (0-1)"
    )
    confidence: float
    metadata: Dict[str, Any] = Field(default_factory=dict)


class BatchSignalPayload(BaseModel):
    """Batch of regime signals for bulk processing."""

    signals: List[RegimeSignalPayload]
    batch_id: str
    created_at: datetime
    source: str = "regime-detection"

    def __len__(self) -> int:
        return len(self.signals)
