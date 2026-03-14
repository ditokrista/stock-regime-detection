"""Markov-Switching Model for regime detection."""

from typing import Dict, Optional, Any

import numpy as np
import pandas as pd

from regime_detection.core.config import MarkovSwitchingConfig
from regime_detection.core.exceptions import ModelFitError
from regime_detection.core.logging import get_logger
from regime_detection.models.base import BaseRegimeModel, ModelMetadata

logger = get_logger(__name__)


class MarkovSwitchingModel(BaseRegimeModel):
    """Hamilton Markov-Switching regression model.

    Uses statsmodels MarkovAutoregression for regime-switching
    with switching mean and/or variance.
    """

    def __init__(
        self,
        config: Optional[MarkovSwitchingConfig] = None,
        model_id: Optional[str] = None,
    ):
        """Initialize Markov-Switching model.

        Args:
            config: Model configuration
            model_id: Unique model identifier
        """
        super().__init__(model_id)
        self.config = config or MarkovSwitchingConfig()
        self._model = None
        self._result = None
        self._n_regimes = self.config.n_regimes
        self._transition_matrix: Optional[np.ndarray] = None

    def fit(
        self,
        X: pd.DataFrame,
        y: Optional[pd.Series] = None,
        **kwargs,
    ) -> "MarkovSwitchingModel":
        """Fit Markov-Switching model.

        Args:
            X: Feature DataFrame - uses first column as target series
            y: Ignored (uses first column of X)
            **kwargs: Additional parameters

        Returns:
            Fitted model instance
        """
        from statsmodels.tsa.regime_switching.markov_autoregression import MarkovAutoregression

        # Use first column as target series
        if y is not None:
            target = y
        else:
            target = X.iloc[:, 0]

        target_clean = target.dropna()
        n_samples = len(target_clean)

        if n_samples < 100:
            raise ModelFitError(
                f"Insufficient samples ({n_samples}) for Markov-Switching model",
                model_type="MarkovSwitching",
                n_samples=n_samples,
            )

        logger.info(
            "Fitting Markov-Switching model",
            n_samples=n_samples,
            n_regimes=self.config.n_regimes,
            switching_variance=self.config.switching_variance,
        )

        # Fit Markov Autoregression
        self._model = MarkovAutoregression(
            endog=target_clean.values,
            k_regimes=self.config.n_regimes,
            order=1,  # AR(1)
            switching_ar=False,
            switching_variance=self.config.switching_variance,
            switching_trend=self.config.switching_trend,
        )

        self._result = self._model.fit()

        # Extract transition matrix
        self._transition_matrix = self._extract_transition_matrix()

        self._is_fitted = True
        self._metadata = ModelMetadata(
            model_type="MarkovSwitching",
            model_id=self.model_id,
            fit_date=pd.Timestamp.now().isoformat(),
            n_samples=n_samples,
            n_features=1,
            params={
                "n_regimes": self.config.n_regimes,
                "switching_variance": self.config.switching_variance,
                "switching_trend": self.config.switching_trend,
            },
            metrics={
                "aic": self._result.aic,
                "bic": self._result.bic,
                "log_likelihood": self._result.llf,
            },
        )

        logger.info(
            "Markov-Switching model fitted",
            aic=self._result.aic,
            bic=self._result.bic,
            log_likelihood=self._result.llf,
        )

        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        """Predict most likely regime for each observation.

        Args:
            X: Feature DataFrame

        Returns:
            Series of regime labels (int)
        """
        if not self._is_fitted:
            raise ValueError("Model must be fitted before prediction")

        # Get smoothed probabilities
        smoothed_probs = self._result.smoothed_marginal_probabilities

        # Most likely regime at each point
        states = np.argmax(smoothed_probs, axis=1)

        # Index alignment
        target_clean = X.iloc[:, 0].dropna()
        result = pd.Series(index=X.index, dtype=float)
        result.loc[target_clean.index[-len(states):]] = states

        return result.astype(int)

    def predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        """Predict regime probabilities.

        Args:
            X: Feature DataFrame

        Returns:
            DataFrame of probabilities
        """
        if not self._is_fitted:
            raise ValueError("Model must be fitted before prediction")

        # Smoothed probabilities
        smoothed_probs = self._result.smoothed_marginal_probabilities

        # Index alignment
        target_clean = X.iloc[:, 0].dropna()
        result = pd.DataFrame(
            index=X.index,
            columns=[f"regime_{i}" for i in range(self._n_regimes)],
            dtype=float,
        )
        result.loc[target_clean.index[-len(smoothed_probs):]] = smoothed_probs

        return result

    def get_transition_matrix(self) -> np.ndarray:
        """Get regime transition probability matrix.

        Returns:
            Transition matrix (n_regimes x n_regimes)
        """
        if not self._is_fitted:
            raise ValueError("Model must be fitted first")
        return self._transition_matrix.copy()

    def get_n_regimes(self) -> int:
        """Get number of regimes."""
        return self._n_regimes

    def get_regime_distribution(
        self,
        X: pd.DataFrame,
    ) -> Dict[int, Dict[str, Any]]:
        """Get distribution parameters for each regime.

        Returns:
            Dictionary mapping regime to parameters
        """
        if not self._is_fitted:
            raise ValueError("Model must be fitted first")

        params = self._result.params
        distributions = {}

        for i in range(self._n_regimes):
            # Extract regime-specific parameters
            regime_params = {}

            # Mean/trend
            if self.config.switching_trend:
                regime_params["mean"] = params.get(f"const[{i}]", 0)
            else:
                regime_params["mean"] = params.get("const", 0)

            # Variance
            if self.config.switching_variance:
                regime_params["variance"] = params.get(f"sigma2[{i}]", 1)
            else:
                regime_params["variance"] = params.get("sigma2", 1)

            distributions[i] = regime_params

        return distributions

    def _extract_transition_matrix(self) -> np.ndarray:
        """Extract transition matrix from fitted model."""
        params = self._result.params

        # Build transition matrix from parameters
        # Format depends on number of regimes
        if self._n_regimes == 2:
            p00 = params.get("p[0->0]", 0.9)
            p11 = params.get("p[1->1]", 0.9)
            transition_matrix = np.array([
                [p00, 1 - p00],
                [1 - p11, p11],
            ])
        else:
            # For more regimes, need to parse transition params differently
            # This is a simplified version
            transition_matrix = np.eye(self._n_regimes) * 0.9
            transition_matrix = transition_matrix / transition_matrix.sum(axis=1, keepdims=True)

        return transition_matrix

    def get_expected_duration(self) -> Dict[int, float]:
        """Get expected duration in each regime.

        Returns:
            Dictionary mapping regime to expected duration (periods)
        """
        if not self._is_fitted:
            raise ValueError("Model must be fitted first")

        transition_matrix = self.get_transition_matrix()
        expected_durations = {}

        for i in range(self._n_regimes):
            # Expected duration = 1 / (1 - p_ii)
            p_stay = transition_matrix[i, i]
            expected_durations[i] = 1 / (1 - p_stay) if p_stay < 1 else np.inf

        return expected_durations
