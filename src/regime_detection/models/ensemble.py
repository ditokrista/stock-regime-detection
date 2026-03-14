"""Ensemble model for regime detection."""

from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass

import numpy as np
import pandas as pd

from regime_detection.core.types import RegimeLabel
from regime_detection.core.logging import get_logger
from regime_detection.models.base import BaseRegimeModel, ModelMetadata

logger = get_logger(__name__)


@dataclass
class WeightedModel:
    """Container for a model and its weight."""

    model: BaseRegimeModel
    weight: float
    name: str


class EnsembleRegimeModel(BaseRegimeModel):
    """Ensemble of multiple regime detection models.

    Combines predictions from multiple models using:
    - Weighted averaging
    - Majority voting
    - Stacking (optional)

    Aggregates confidence scores across models.
    """

    def __init__(
        self,
        models: Optional[List[Tuple[BaseRegimeModel, float]]] = None,
        voting: str = "weighted",  # 'weighted', 'majority', 'soft'
        model_id: Optional[str] = None,
    ):
        """Initialize ensemble model.

        Args:
            models: List of (model, weight) tuples
            voting: Voting method ('weighted', 'majority', 'soft')
            model_id: Unique model identifier
        """
        super().__init__(model_id)
        self.voting = voting
        self._models: List[WeightedModel] = []

        if models:
            for i, (model, weight) in enumerate(models):
                self.add_model(model, weight, name=f"model_{i}")

        self._transition_matrix: Optional[np.ndarray] = None
        self._n_regimes = 6  # Standard number of regimes

    def add_model(
        self,
        model: BaseRegimeModel,
        weight: float = 1.0,
        name: Optional[str] = None,
    ) -> None:
        """Add a model to the ensemble.

        Args:
            model: Regime model instance
            weight: Model weight in ensemble
            name: Optional model name
        """
        self._models.append(WeightedModel(
            model=model,
            weight=weight,
            name=name or model.__class__.__name__,
        ))
        logger.debug(f"Added model to ensemble", name=name, weight=weight)

    def fit(
        self,
        X: pd.DataFrame,
        y: Optional[pd.Series] = None,
        **kwargs,
    ) -> "EnsembleRegimeModel":
        """Fit all models in the ensemble.

        Args:
            X: Feature DataFrame
            y: Optional target labels
            **kwargs: Additional parameters

        Returns:
            Fitted ensemble instance
        """
        if not self._models:
            raise ValueError("No models in ensemble. Add models before fitting.")

        logger.info(
            "Fitting ensemble",
            n_models=len(self._models),
            voting=self.voting,
        )

        # Fit each model
        for wm in self._models:
            logger.debug(f"Fitting {wm.name}")
            wm.model.fit(X, y, **kwargs)

        # Normalize weights
        total_weight = sum(wm.weight for wm in self._models)
        for wm in self._models:
            wm.weight = wm.weight / total_weight

        # Estimate ensemble transition matrix
        predictions = self.predict(X)
        self._transition_matrix = self._estimate_transition_matrix(predictions.values)

        self._is_fitted = True
        self._metadata = ModelMetadata(
            model_type="Ensemble",
            model_id=self.model_id,
            fit_date=pd.Timestamp.now().isoformat(),
            n_samples=len(X),
            n_features=X.shape[1],
            params={
                "voting": self.voting,
                "models": [wm.name for wm in self._models],
                "weights": [wm.weight for wm in self._models],
            },
        )

        logger.info("Ensemble fitted", n_models=len(self._models))

        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        """Predict regime using ensemble voting.

        Args:
            X: Feature DataFrame

        Returns:
            Series of regime labels
        """
        if not self._is_fitted:
            raise ValueError("Ensemble must be fitted before prediction")

        if self.voting == "weighted":
            return self._weighted_predict(X)
        elif self.voting == "majority":
            return self._majority_predict(X)
        elif self.voting == "soft":
            return self._soft_predict(X)
        else:
            raise ValueError(f"Unknown voting method: {self.voting}")

    def _weighted_predict(self, X: pd.DataFrame) -> pd.Series:
        """Weighted average of probability predictions."""
        # Aggregate probabilities
        proba = self.predict_proba(X)

        # Most likely regime
        predictions = proba.idxmax(axis=1)
        predictions = predictions.str.replace("regime_", "").astype(int)

        return predictions

    def _majority_predict(self, X: pd.DataFrame) -> pd.Series:
        """Majority vote on predictions."""
        all_predictions = []

        for wm in self._models:
            pred = wm.model.predict(X)
            all_predictions.append(pred.values)

        # Stack and take mode
        stacked = np.vstack(all_predictions)

        # Most common prediction for each observation
        from scipy.stats import mode
        modes, _ = mode(stacked, axis=0, keepdims=True)

        return pd.Series(modes.flatten(), index=X.index)

    def _soft_predict(self, X: pd.DataFrame) -> pd.Series:
        """Soft voting using probability averaging."""
        return self._weighted_predict(X)

    def predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        """Aggregate probability predictions.

        Args:
            X: Feature DataFrame

        Returns:
            DataFrame of aggregated probabilities
        """
        if not self._is_fitted:
            raise ValueError("Ensemble must be fitted before prediction")

        # Get probabilities from each model
        all_proba = []
        weights = []

        for wm in self._models:
            proba = wm.model.predict_proba(X)
            all_proba.append(proba)
            weights.append(wm.weight)

        # Weighted average
        weights = np.array(weights)
        weighted_proba = np.zeros_like(all_proba[0].values)

        for proba, w in zip(all_proba, weights):
            # Handle NaN by filling with 0
            proba_values = proba.fillna(0).values
            weighted_proba += proba_values * w

        return pd.DataFrame(
            weighted_proba,
            index=X.index,
            columns=[f"regime_{i}" for i in range(weighted_proba.shape[1])],
        )

    def get_transition_matrix(self) -> np.ndarray:
        """Get ensemble transition matrix."""
        if self._transition_matrix is None:
            raise ValueError("Model must be fitted first")
        return self._transition_matrix.copy()

    def get_n_regimes(self) -> int:
        """Get number of regimes."""
        return self._n_regimes

    def _estimate_transition_matrix(self, regimes: np.ndarray) -> np.ndarray:
        """Estimate transition matrix from regime sequence."""
        n = self._n_regimes
        counts = np.zeros((n, n))

        for i in range(len(regimes) - 1):
            if pd.notna(regimes[i]) and pd.notna(regimes[i + 1]):
                counts[int(regimes[i]), int(regimes[i + 1])] += 1

        row_sums = counts.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        return counts / row_sums

    def get_model_agreement(self, X: pd.DataFrame) -> pd.Series:
        """Calculate agreement between models.

        High agreement indicates clear regime signal.
        Low agreement suggests regime transition.

        Args:
            X: Feature DataFrame

        Returns:
            Series of agreement scores (0-1)
        """
        if not self._is_fitted:
            raise ValueError("Ensemble must be fitted first")

        # Get predictions from each model
        all_predictions = []
        for wm in self._models:
            pred = wm.model.predict(X)
            all_predictions.append(pred.values)

        stacked = np.vstack(all_predictions)

        # Agreement = proportion of models that agree with mode
        agreement_scores = []
        for i in range(stacked.shape[1]):
            col = stacked[:, i]
            col = col[~pd.isna(col)]
            if len(col) == 0:
                agreement_scores.append(np.nan)
            else:
                from scipy.stats import mode
                mode_val, count = mode(col)
                agreement = count[0] / len(col)
                agreement_scores.append(agreement)

        return pd.Series(agreement_scores, index=X.index)

    def get_model_predictions(self, X: pd.DataFrame) -> pd.DataFrame:
        """Get predictions from each individual model.

        Args:
            X: Feature DataFrame

        Returns:
            DataFrame with columns for each model's predictions
        """
        if not self._is_fitted:
            raise ValueError("Ensemble must be fitted first")

        predictions = {}
        for wm in self._models:
            predictions[wm.name] = wm.model.predict(X)

        return pd.DataFrame(predictions)

    def update_weights(self, weights: Dict[str, float]) -> None:
        """Update model weights.

        Args:
            weights: Dictionary mapping model name to new weight
        """
        for wm in self._models:
            if wm.name in weights:
                wm.weight = weights[wm.name]

        # Re-normalize
        total = sum(wm.weight for wm in self._models)
        for wm in self._models:
            wm.weight /= total

        logger.info("Updated ensemble weights", weights={wm.name: wm.weight for wm in self._models})
