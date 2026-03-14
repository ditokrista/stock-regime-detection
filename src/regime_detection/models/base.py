"""Base class for regime detection models."""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass

import numpy as np
import pandas as pd

from regime_detection.core.types import RegimeLabel, RegimeSignal


@dataclass
class ModelMetadata:
    """Metadata for a fitted model."""

    model_type: str
    model_id: str
    fit_date: str
    n_samples: int
    n_features: int
    params: Dict[str, Any]
    metrics: Optional[Dict[str, float]] = None


class BaseRegimeModel(ABC):
    """Abstract base class for regime detection models.

    All regime models must implement:
    - fit(): Train the model on historical data
    - predict(): Generate regime predictions
    - predict_proba(): Get probability distribution over regimes
    - get_transition_matrix(): Get regime transition probabilities
    """

    def __init__(self, model_id: Optional[str] = None):
        """Initialize the model.

        Args:
            model_id: Unique identifier for this model instance
        """
        self.model_id = model_id or self._generate_id()
        self._is_fitted = False
        self._metadata: Optional[ModelMetadata] = None

    @abstractmethod
    def fit(
        self,
        X: pd.DataFrame,
        y: Optional[pd.Series] = None,
        **kwargs,
    ) -> "BaseRegimeModel":
        """Fit the model to training data.

        Args:
            X: Feature DataFrame (observations x features)
            y: Optional target labels (for supervised models)
            **kwargs: Additional model-specific parameters

        Returns:
            Fitted model instance
        """
        pass

    @abstractmethod
    def predict(
        self,
        X: pd.DataFrame,
    ) -> pd.Series:
        """Predict regime labels for observations.

        Args:
            X: Feature DataFrame

        Returns:
            Series of regime labels (int or RegimeLabel)
        """
        pass

    @abstractmethod
    def predict_proba(
        self,
        X: pd.DataFrame,
    ) -> pd.DataFrame:
        """Predict regime probabilities for observations.

        Args:
            X: Feature DataFrame

        Returns:
            DataFrame of probabilities (n_samples x n_regimes)
        """
        pass

    @abstractmethod
    def get_transition_matrix(self) -> np.ndarray:
        """Get the regime transition probability matrix.

        Returns:
            Transition matrix (n_regimes x n_regimes)
        """
        pass

    def get_n_regimes(self) -> int:
        """Get the number of regimes.

        Returns:
            Number of regime states
        """
        raise NotImplementedError("Subclass must implement get_n_regimes")

    def get_regime_distribution(
        self,
        X: pd.DataFrame,
    ) -> Dict[int, Dict[str, float]]:
        """Get distribution statistics for each regime.

        Args:
            X: Feature DataFrame used for fitting

        Returns:
            Dictionary mapping regime to distribution stats
        """
        raise NotImplementedError("Subclass must implement get_regime_distribution")

    def generate_signal(
        self,
        X: pd.DataFrame,
        timestamp: pd.Timestamp,
        regime_mapping: Optional[Dict[int, RegimeLabel]] = None,
    ) -> RegimeSignal:
        """Generate a regime signal for the latest observation.

        Args:
            X: Feature DataFrame (uses last row)
            timestamp: Signal timestamp
            regime_mapping: Optional mapping from state int to RegimeLabel

        Returns:
            RegimeSignal with prediction details
        """
        if not self._is_fitted:
            raise ValueError("Model must be fitted before generating signals")

        # Get prediction and probabilities
        pred = self.predict(X.iloc[[-1]])[0]
        proba = self.predict_proba(X.iloc[[-1]]).iloc[0]

        # Map to RegimeLabel
        if regime_mapping is not None:
            label = regime_mapping.get(pred, RegimeLabel.TRANSITION)
        else:
            label = RegimeLabel.from_int(pred)

        # Build transition probabilities
        transition_matrix = self.get_transition_matrix()
        transition_probs = {
            RegimeLabel.from_int(i): transition_matrix[pred, i]
            for i in range(transition_matrix.shape[0])
        }

        return RegimeSignal(
            timestamp=timestamp,
            regime_label=label,
            confidence=proba.max(),
            transition_probs=transition_probs,
            model_id=self.model_id,
            metadata={"state": int(pred)},
        )

    def get_metadata(self) -> ModelMetadata:
        """Get model metadata.

        Returns:
            ModelMetadata instance
        """
        if self._metadata is None:
            raise ValueError("Model has not been fitted")
        return self._metadata

    @property
    def is_fitted(self) -> bool:
        """Check if model is fitted."""
        return self._is_fitted

    def _generate_id(self) -> str:
        """Generate a unique model ID."""
        import uuid
        return f"{self.__class__.__name__}_{uuid.uuid4().hex[:8]}"

    def save(self, path: str) -> None:
        """Save model to disk.

        Args:
            path: File path to save model
        """
        import joblib
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str) -> "BaseRegimeModel":
        """Load model from disk.

        Args:
            path: File path to load model from

        Returns:
            Loaded model instance
        """
        import joblib
        return joblib.load(path)
