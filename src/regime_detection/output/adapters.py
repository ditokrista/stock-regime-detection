"""Adapters for translating regime signals to downstream formats."""

from typing import Dict, Any, Optional

from regime_detection.core.types import RegimeLabel
from regime_detection.core.logging import get_logger
from regime_detection.output.schema import RegimeSignalPayload, TradeSizingInput

logger = get_logger(__name__)


class TradeSizingAdapter:
    """Adapter translating regime signals to trade-sizing engine input.

    Maps regime classifications to position sizing parameters:
    - Position scale factor
    - Volatility target multiplier
    - Maximum exposure caps
    """

    # Default regime-to-sizing mappings
    DEFAULT_REGIME_PARAMS = {
        RegimeLabel.RISK_ON: {
            "position_scale_factor": 1.0,
            "vol_target_multiplier": 1.0,
            "max_exposure_cap": 1.0,
        },
        RegimeLabel.RISK_OFF: {
            "position_scale_factor": 0.5,
            "vol_target_multiplier": 0.75,
            "max_exposure_cap": 0.6,
        },
        RegimeLabel.CRISIS: {
            "position_scale_factor": 0.0,
            "vol_target_multiplier": 0.5,
            "max_exposure_cap": 0.2,
        },
        RegimeLabel.LOW_VOL: {
            "position_scale_factor": 1.2,
            "vol_target_multiplier": 1.1,
            "max_exposure_cap": 1.0,
        },
        RegimeLabel.HIGH_VOL: {
            "position_scale_factor": 0.7,
            "vol_target_multiplier": 0.85,
            "max_exposure_cap": 0.7,
        },
        RegimeLabel.TRANSITION: {
            "position_scale_factor": 0.6,
            "vol_target_multiplier": 0.8,
            "max_exposure_cap": 0.5,
        },
    }

    def __init__(
        self,
        regime_params: Optional[Dict[RegimeLabel, Dict[str, float]]] = None,
        confidence_weighting: bool = True,
        min_confidence_threshold: float = 0.5,
    ):
        """Initialize trade-sizing adapter.

        Args:
            regime_params: Custom regime-to-sizing mappings
            confidence_weighting: Whether to weight by signal confidence
            min_confidence_threshold: Minimum confidence to use full scaling
        """
        self.regime_params = regime_params or self.DEFAULT_REGIME_PARAMS
        self.confidence_weighting = confidence_weighting
        self.min_confidence_threshold = min_confidence_threshold

    def adapt(
        self,
        payload: RegimeSignalPayload,
    ) -> TradeSizingInput:
        """Adapt regime signal to trade-sizing input.

        Args:
            payload: Regime signal payload

        Returns:
            TradeSizingInput for trade-sizing engine
        """
        # Parse regime label
        regime_label = RegimeLabel(payload.regime_label)

        # Get base parameters for regime
        base_params = self.regime_params.get(
            regime_label,
            self.DEFAULT_REGIME_PARAMS.get(regime_label, self.DEFAULT_REGIME_PARAMS[RegimeLabel.TRANSITION])
        )

        # Apply confidence weighting if enabled
        if self.confidence_weighting:
            params = self._apply_confidence_weighting(
                base_params,
                payload.confidence,
            )
        else:
            params = base_params.copy()

        # Create trade-sizing input
        return TradeSizingInput(
            timestamp=payload.timestamp,
            regime=payload.regime_label,
            position_scale_factor=params["position_scale_factor"],
            vol_target_multiplier=params["vol_target_multiplier"],
            max_exposure_cap=params["max_exposure_cap"],
            confidence=payload.confidence,
            metadata={
                "model_id": payload.model_id,
                "signal_quality": payload.signal_quality,
                "transition_probs": payload.transition_probs.model_dump(),
            },
        )

    def _apply_confidence_weighting(
        self,
        params: Dict[str, float],
        confidence: float,
    ) -> Dict[str, float]:
        """Apply confidence-based weighting to parameters.

        Lower confidence results in more conservative sizing.
        """
        if confidence >= self.min_confidence_threshold:
            return params

        # Reduce scaling when confidence is low
        weight = confidence / self.min_confidence_threshold

        return {
            "position_scale_factor": params["position_scale_factor"] * weight,
            "vol_target_multiplier": params["vol_target_multiplier"] * weight,
            "max_exposure_cap": params["max_exposure_cap"] * weight,
        }

    def adapt_batch(
        self,
        payloads: list[RegimeSignalPayload],
    ) -> list[TradeSizingInput]:
        """Adapt multiple signals.

        Args:
            payloads: List of regime signal payloads

        Returns:
            List of trade-sizing inputs
        """
        return [self.adapt(p) for p in payloads]

    def get_regime_summary(
        self,
        payload: RegimeSignalPayload,
    ) -> Dict[str, Any]:
        """Get summary of regime implications for logging/debugging.

        Args:
            payload: Regime signal payload

        Returns:
            Summary dictionary
        """
        regime_label = RegimeLabel(payload.regime_label)
        params = self.regime_params.get(
            regime_label,
            self.DEFAULT_REGIME_PARAMS[RegimeLabel.TRANSITION]
        )

        return {
            "regime": regime_label.value,
            "interpretation": self._get_regime_interpretation(regime_label),
            "sizing_implications": {
                "position_scale": params["position_scale_factor"],
                "vol_target": params["vol_target_multiplier"],
                "exposure_cap": params["max_exposure_cap"],
            },
            "confidence_adjusted": self.confidence_weighting and payload.confidence < self.min_confidence_threshold,
        }

    def _get_regime_interpretation(self, regime: RegimeLabel) -> str:
        """Get human-readable interpretation of regime."""
        interpretations = {
            RegimeLabel.RISK_ON: "Bullish environment - full risk allocation",
            RegimeLabel.RISK_OFF: "Risk aversion - reduced exposure",
            RegimeLabel.CRISIS: "Market stress - minimal/no exposure",
            RegimeLabel.LOW_VOL: "Complacent market - levered exposure possible",
            RegimeLabel.HIGH_VOL: "Elevated uncertainty - cautious positioning",
            RegimeLabel.TRANSITION: "Regime change - defensive positioning",
        }
        return interpretations.get(regime, "Unknown regime")


class RiskManagementAdapter:
    """Adapter for risk management system integration.

    Translates regime signals to risk limits and alerts.
    """

    def __init__(
        self,
        crisis_threshold: float = 0.7,
        transition_alert_threshold: float = 0.3,
    ):
        """Initialize risk management adapter.

        Args:
            crisis_threshold: Probability threshold to trigger crisis alert
            transition_alert_threshold: Probability threshold for transition warning
        """
        self.crisis_threshold = crisis_threshold
        self.transition_alert_threshold = transition_alert_threshold

    def adapt(
        self,
        payload: RegimeSignalPayload,
    ) -> Dict[str, Any]:
        """Adapt signal to risk management format.

        Args:
            payload: Regime signal payload

        Returns:
            Risk management data structure
        """
        regime_label = RegimeLabel(payload.regime_label)

        # Determine alerts
        alerts = []

        # Crisis probability alert
        crisis_prob = payload.transition_probs.crisis
        if crisis_prob >= self.crisis_threshold:
            alerts.append({
                "type": "CRISIS_PROBABILITY",
                "severity": "HIGH",
                "message": f"Crisis probability at {crisis_prob:.1%}",
                "value": crisis_prob,
            })

        # Regime transition alert
        transition_prob = payload.transition_probs.transition
        if transition_prob >= self.transition_alert_threshold:
            alerts.append({
                "type": "REGIME_TRANSITION",
                "severity": "MEDIUM",
                "message": f"Regime transition probability at {transition_prob:.1%}",
                "value": transition_prob,
            })

        # Current regime alert
        if regime_label == RegimeLabel.CRISIS:
            alerts.append({
                "type": "CRISIS_REGIME",
                "severity": "CRITICAL",
                "message": "Currently in CRISIS regime",
                "value": None,
            })

        return {
            "timestamp": payload.timestamp.isoformat(),
            "current_regime": regime_label.value,
            "confidence": payload.confidence,
            "crisis_probability": crisis_prob,
            "risk_limits": self._get_risk_limits(regime_label, payload.confidence),
            "alerts": alerts,
            "metadata": {
                "model_id": payload.model_id,
                "signal_quality": payload.signal_quality,
            },
        }

    def _get_risk_limits(
        self,
        regime: RegimeLabel,
        confidence: float,
    ) -> Dict[str, float]:
        """Get recommended risk limits based on regime."""
        base_limits = {
            RegimeLabel.RISK_ON: {"var_limit": 0.02, "max_drawdown": 0.10},
            RegimeLabel.RISK_OFF: {"var_limit": 0.015, "max_drawdown": 0.07},
            RegimeLabel.CRISIS: {"var_limit": 0.005, "max_drawdown": 0.03},
            RegimeLabel.LOW_VOL: {"var_limit": 0.025, "max_drawdown": 0.12},
            RegimeLabel.HIGH_VOL: {"var_limit": 0.015, "max_drawdown": 0.08},
            RegimeLabel.TRANSITION: {"var_limit": 0.01, "max_drawdown": 0.05},
        }

        limits = base_limits.get(regime, base_limits[RegimeLabel.TRANSITION])

        # Adjust for confidence
        if confidence < 0.6:
            limits = {k: v * 0.7 for k, v in limits.items()}

        return limits
