"""Hidden Markov Model for regime detection."""

from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass

import numpy as np
import pandas as pd

from regime_detection.core.config import HMMConfig
from regime_detection.core.exceptions import ModelFitError
from regime_detection.core.logging import get_logger
from regime_detection.models.base import BaseRegimeModel, ModelMetadata

logger = get_logger(__name__)


class HMMRegimeModel(BaseRegimeModel):
    """Gaussian Hidden Markov Model for regime detection.

    Uses hmmlearn library to fit a Gaussian HMM on return/vol features.
    BIC-based state selection for optimal number of regimes.
    """

    def __init__(
        self,
        config: Optional[HMMConfig] = None,
        model_id: Optional[str] = None,
    ):
        """Initialize HMM model.

        Args:
            config: HMM configuration
            model_id: Unique model identifier
        """
        super().__init__(model_id)
        self.config = config or HMMConfig()
        self._model = None
        self._n_regimes = self.config.n_states
        self._transition_matrix: Optional[np.ndarray] = None

    def fit(
        self,
        X: pd.DataFrame,
        y: Optional[pd.Series] = None,
        **kwargs,
    ) -> "HMMRegimeModel":
        """Fit Gaussian HMM to feature data.

        Args:
            X: Feature DataFrame (observations x features)
            y: Ignored (unsupervised)
            **kwargs: Additional parameters

        Returns:
            Fitted model instance
        """
        from hmmlearn import hmm

        # Drop NaN values
        X_clean = X.dropna()
        n_samples = len(X_clean)

        if n_samples < self.config.n_states * 10:
            raise ModelFitError(
                f"Insufficient samples ({n_samples}) for {self.config.n_states} states",
                model_type="HMM",
                n_samples=n_samples,
            )

        logger.info(
            "Fitting HMM",
            n_samples=n_samples,
            n_features=X_clean.shape[1],
            n_states=self.config.n_states,
        )

        # Initialize and fit model
        self._model = hmm.GaussianHMM(
            n_components=self.config.n_states,
            covariance_type=self.config.covariance_type,
            n_iter=self.config.n_iter,
            random_state=self.config.random_state,
        )

        self._model.fit(X_clean.values)

        # Store transition matrix
        self._transition_matrix = self._model.transmat_

        # Compute BIC for model selection logging
        log_likelihood = self._model.score(X_clean.values)
        n_params = self._count_parameters(X_clean.shape[1])
        bic = -2 * log_likelihood + n_params * np.log(n_samples)

        self._is_fitted = True
        self._metadata = ModelMetadata(
            model_type="HMM",
            model_id=self.model_id,
            fit_date=pd.Timestamp.now().isoformat(),
            n_samples=n_samples,
            n_features=X_clean.shape[1],
            params={
                "n_states": self.config.n_states,
                "covariance_type": self.config.covariance_type,
                "n_iter": self.config.n_iter,
            },
            metrics={"log_likelihood": log_likelihood, "bic": bic},
        )

        logger.info(
            "HMM fitted",
            log_likelihood=log_likelihood,
            bic=bic,
            converged=self._model.monitor_.converged,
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

        X_clean = X.dropna()
        states = self._model.predict(X_clean.values)

        # Reindex to original
        result = pd.Series(index=X.index, dtype=float)
        result.loc[X_clean.index] = states

        return result.astype(int)

    def predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        """Predict regime probabilities for each observation.

        Args:
            X: Feature DataFrame

        Returns:
            DataFrame of probabilities (n_samples x n_regimes)
        """
        if not self._is_fitted:
            raise ValueError("Model must be fitted before prediction")

        X_clean = X.dropna()
        probs = self._model.predict_proba(X_clean.values)

        # Create DataFrame with proper indexing
        result = pd.DataFrame(
            index=X.index,
            columns=[f"regime_{i}" for i in range(self._n_regimes)],
            dtype=float,
        )
        result.loc[X_clean.index] = probs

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
        """Get Gaussian distribution parameters for each regime.

        Returns:
            Dictionary mapping regime to {mean, cov} parameters
        """
        if not self._is_fitted:
            raise ValueError("Model must be fitted first")

        distributions = {}
        for i in range(self._n_regimes):
            distributions[i] = {
                "mean": self._model.means_[i],
                "covariance": self._model.covars_[i],
                "prior_probability": self._model.startprob_[i],
            }

        return distributions

    def _count_parameters(self, n_features: int) -> int:
        """Count total number of model parameters."""
        n = self._n_regimes

        # Transition matrix
        n_params = n * (n - 1)

        # Initial probabilities
        n_params += n - 1

        # Gaussian parameters
        n_params += n * n_features  # means

        if self.config.covariance_type == "full":
            n_params += n * n_features * (n_features + 1) / 2
        elif self.config.covariance_type == "diag":
            n_params += n * n_features
        elif self.config.covariance_type == "spherical":
            n_params += n
        elif self.config.covariance_type == "tied":
            n_params += n_features * (n_features + 1) / 2

        return int(n_params)

    def select_n_states_by_bic(
        self,
        X: pd.DataFrame,
        min_states: int = 2,
        max_states: int = 5,
    ) -> int:
        """Select optimal number of states using BIC.

        Args:
            X: Feature DataFrame
            min_states: Minimum states to try
            max_states: Maximum states to try

        Returns:
            Optimal number of states
        """
        from hmmlearn import hmm

        X_clean = X.dropna()
        n_samples = len(X_clean)
        n_features = X_clean.shape[1]

        best_bic = np.inf
        best_n = min_states

        results = []

        for n in range(min_states, max_states + 1):
            if n_samples < n * 10:
                logger.warning(f"Skipping {n} states: insufficient samples")
                continue

            model = hmm.GaussianHMM(
                n_components=n,
                covariance_type=self.config.covariance_type,
                n_iter=self.config.n_iter,
                random_state=self.config.random_state,
            )

            try:
                model.fit(X_clean.values)
                log_likelihood = model.score(X_clean.values)

                # Count parameters
                n_params = n * (n - 1) + (n - 1) + n * n_features
                if self.config.covariance_type == "full":
                    n_params += n * n_features * (n_features + 1) / 2
                else:
                    n_params += n * n_features

                bic = -2 * log_likelihood + n_params * np.log(n_samples)

                results.append((n, bic, log_likelihood))

                if bic < best_bic:
                    best_bic = bic
                    best_n = n

                logger.debug(
                    "BIC evaluation",
                    n_states=n,
                    bic=bic,
                    log_likelihood=log_likelihood,
                )

            except Exception as e:
                logger.warning(f"Failed to fit {n} states: {e}")
                continue

        logger.info(
            "BIC state selection complete",
            best_n_states=best_n,
            best_bic=best_bic,
        )

        return best_n

    def decode(self, X: pd.DataFrame, algorithm: str = "viterbi") -> pd.Series:
        """Decode the most likely state sequence.

        Args:
            X: Feature DataFrame
            algorithm: 'viterbi' or 'map'

        Returns:
            Series of decoded states
        """
        if not self._is_fitted:
            raise ValueError("Model must be fitted first")

        X_clean = X.dropna()
        log_prob, states = self._model.decode(X_clean.values, algorithm=algorithm)

        result = pd.Series(index=X.index, dtype=float)
        result.loc[X_clean.index] = states

        return result.astype(int), log_prob
