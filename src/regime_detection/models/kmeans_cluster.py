"""Clustering-based regime detection models."""

from typing import Dict, List, Optional, Any, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score

from regime_detection.core.config import KMeansConfig
from regime_detection.core.exceptions import ModelFitError
from regime_detection.core.logging import get_logger
from regime_detection.models.base import BaseRegimeModel, ModelMetadata

logger = get_logger(__name__)


class KMeansRegimeModel(BaseRegimeModel):
    """K-Means clustering for regime detection.

    Partitions feature space into k clusters, each representing
    a market regime. Uses silhouette score for optimal k selection.
    """

    def __init__(
        self,
        config: Optional[KMeansConfig] = None,
        model_id: Optional[str] = None,
    ):
        """Initialize K-Means model.

        Args:
            config: K-Means configuration
            model_id: Unique model identifier
        """
        super().__init__(model_id)
        self.config = config or KMeansConfig()
        self._model: Optional[KMeans] = None
        self._n_regimes = self.config.n_clusters
        self._transition_matrix: Optional[np.ndarray] = None
        self._cluster_centers: Optional[np.ndarray] = None

    def fit(
        self,
        X: pd.DataFrame,
        y: Optional[pd.Series] = None,
        **kwargs,
    ) -> "KMeansRegimeModel":
        """Fit K-Means to feature data.

        Args:
            X: Feature DataFrame
            y: Ignored (unsupervised)
            **kwargs: Additional parameters

        Returns:
            Fitted model instance
        """
        X_clean = X.dropna()
        n_samples = len(X_clean)

        if n_samples < self.config.n_clusters * 5:
            raise ModelFitError(
                f"Insufficient samples ({n_samples}) for {self.config.n_clusters} clusters",
                model_type="KMeans",
                n_samples=n_samples,
            )

        logger.info(
            "Fitting K-Means",
            n_samples=n_samples,
            n_clusters=self.config.n_clusters,
        )

        # Fit K-Means
        self._model = KMeans(
            n_clusters=self.config.n_clusters,
            n_init=self.config.n_init,
            random_state=self.config.random_state,
        )

        labels = self._model.fit_predict(X_clean.values)
        self._cluster_centers = self._model.cluster_centers_

        # Compute silhouette score
        silhouette = silhouette_score(X_clean.values, labels)

        # Estimate transition matrix from state sequence
        self._transition_matrix = self._estimate_transition_matrix(labels)

        self._is_fitted = True
        self._metadata = ModelMetadata(
            model_type="KMeans",
            model_id=self.model_id,
            fit_date=pd.Timestamp.now().isoformat(),
            n_samples=n_samples,
            n_features=X_clean.shape[1],
            params={
                "n_clusters": self.config.n_clusters,
                "n_init": self.config.n_init,
            },
            metrics={
                "inertia": self._model.inertia_,
                "silhouette_score": silhouette,
            },
        )

        logger.info(
            "K-Means fitted",
            inertia=self._model.inertia_,
            silhouette_score=silhouette,
        )

        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        """Predict cluster/regime for each observation.

        Args:
            X: Feature DataFrame

        Returns:
            Series of regime labels
        """
        if not self._is_fitted:
            raise ValueError("Model must be fitted before prediction")

        X_clean = X.dropna()
        labels = self._model.predict(X_clean.values)

        result = pd.Series(index=X.index, dtype=float)
        result.loc[X_clean.index] = labels

        return result.astype(int)

    def predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        """Predict soft assignment probabilities.

        Uses distance to cluster centers for soft assignment.

        Args:
            X: Feature DataFrame

        Returns:
            DataFrame of probabilities
        """
        if not self._is_fitted:
            raise ValueError("Model must be fitted before prediction")

        X_clean = X.dropna()

        # Compute distances to each cluster center
        distances = np.zeros((len(X_clean), self._n_regimes))
        for i in range(self._n_regimes):
            distances[:, i] = np.linalg.norm(
                X_clean.values - self._cluster_centers[i], axis=1
            )

        # Convert to probabilities using softmax
        # Negative distance (closer = higher prob)
        exp_dist = np.exp(-distances)
        probs = exp_dist / exp_dist.sum(axis=1, keepdims=True)

        result = pd.DataFrame(
            index=X.index,
            columns=[f"regime_{i}" for i in range(self._n_regimes)],
            dtype=float,
        )
        result.loc[X_clean.index] = probs

        return result

    def get_transition_matrix(self) -> np.ndarray:
        """Get estimated transition probability matrix.

        Returns:
            Transition matrix
        """
        if not self._is_fitted:
            raise ValueError("Model must be fitted first")
        return self._transition_matrix.copy()

    def get_n_regimes(self) -> int:
        """Get number of regimes."""
        return self._n_regimes

    def _estimate_transition_matrix(self, labels: np.ndarray) -> np.ndarray:
        """Estimate transition matrix from observed state sequence."""
        n = self._n_regimes
        counts = np.zeros((n, n))

        for i in range(len(labels) - 1):
            counts[labels[i], labels[i + 1]] += 1

        # Normalize rows
        row_sums = counts.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1  # Avoid division by zero
        transition_matrix = counts / row_sums

        return transition_matrix

    def select_n_clusters_by_silhouette(
        self,
        X: pd.DataFrame,
        min_clusters: int = 2,
        max_clusters: int = 6,
    ) -> int:
        """Select optimal number of clusters using silhouette score.

        Args:
            X: Feature DataFrame
            min_clusters: Minimum clusters to try
            max_clusters: Maximum clusters to try

        Returns:
            Optimal number of clusters
        """
        X_clean = X.dropna()
        best_score = -1
        best_n = min_clusters

        results = []

        for n in range(min_clusters, max_clusters + 1):
            model = KMeans(
                n_clusters=n,
                n_init=self.config.n_init,
                random_state=self.config.random_state,
            )

            try:
                labels = model.fit_predict(X_clean.values)
                score = silhouette_score(X_clean.values, labels)
                results.append((n, score))

                if score > best_score:
                    best_score = score
                    best_n = n

                logger.debug("Silhouette evaluation", n_clusters=n, score=score)

            except Exception as e:
                logger.warning(f"Failed to fit {n} clusters: {e}")
                continue

        logger.info(
            "Silhouette cluster selection complete",
            best_n_clusters=best_n,
            best_score=best_score,
        )

        return best_n


class GMMRegimeModel(BaseRegimeModel):
    """Gaussian Mixture Model for regime detection.

    Probabilistic clustering with soft assignments.
    """

    def __init__(
        self,
        n_components: int = 4,
        covariance_type: str = "full",
        n_init: int = 10,
        random_state: int = 42,
        model_id: Optional[str] = None,
    ):
        """Initialize GMM model.

        Args:
            n_components: Number of mixture components
            covariance_type: Type of covariance parameters
            n_init: Number of initializations
            random_state: Random seed
            model_id: Unique model identifier
        """
        super().__init__(model_id)
        self.n_components = n_components
        self.covariance_type = covariance_type
        self.n_init = n_init
        self.random_state = random_state
        self._model: Optional[GaussianMixture] = None
        self._transition_matrix: Optional[np.ndarray] = None

    def fit(
        self,
        X: pd.DataFrame,
        y: Optional[pd.Series] = None,
        **kwargs,
    ) -> "GMMRegimeModel":
        """Fit GMM to feature data."""
        X_clean = X.dropna()
        n_samples = len(X_clean)

        if n_samples < self.n_components * 5:
            raise ModelFitError(
                f"Insufficient samples ({n_samples})",
                model_type="GMM",
                n_samples=n_samples,
            )

        logger.info(
            "Fitting GMM",
            n_samples=n_samples,
            n_components=self.n_components,
        )

        self._model = GaussianMixture(
            n_components=self.n_components,
            covariance_type=self.covariance_type,
            n_init=self.n_init,
            random_state=self.random_state,
        )

        self._model.fit(X_clean.values)

        # Estimate transition matrix
        labels = self._model.predict(X_clean.values)
        self._transition_matrix = self._estimate_transition_matrix(labels)

        self._is_fitted = True
        self._metadata = ModelMetadata(
            model_type="GMM",
            model_id=self.model_id,
            fit_date=pd.Timestamp.now().isoformat(),
            n_samples=n_samples,
            n_features=X_clean.shape[1],
            params={
                "n_components": self.n_components,
                "covariance_type": self.covariance_type,
            },
            metrics={
                "log_likelihood": self._model.score(X_clean.values) * n_samples,
                "bic": self._model.bic(X_clean.values),
                "aic": self._model.aic(X_clean.values),
            },
        )

        logger.info(
            "GMM fitted",
            log_likelihood=self._metadata.metrics["log_likelihood"],
            bic=self._metadata.metrics["bic"],
        )

        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        """Predict most likely component for each observation."""
        if not self._is_fitted:
            raise ValueError("Model must be fitted before prediction")

        X_clean = X.dropna()
        labels = self._model.predict(X_clean.values)

        result = pd.Series(index=X.index, dtype=float)
        result.loc[X_clean.index] = labels

        return result.astype(int)

    def predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        """Predict component probabilities."""
        if not self._is_fitted:
            raise ValueError("Model must be fitted before prediction")

        X_clean = X.dropna()
        probs = self._model.predict_proba(X_clean.values)

        result = pd.DataFrame(
            index=X.index,
            columns=[f"regime_{i}" for i in range(self.n_components)],
            dtype=float,
        )
        result.loc[X_clean.index] = probs

        return result

    def get_transition_matrix(self) -> np.ndarray:
        """Get estimated transition matrix."""
        if not self._is_fitted:
            raise ValueError("Model must be fitted first")
        return self._transition_matrix.copy()

    def get_n_regimes(self) -> int:
        """Get number of regimes."""
        return self.n_components

    def _estimate_transition_matrix(self, labels: np.ndarray) -> np.ndarray:
        """Estimate transition matrix from state sequence."""
        n = self.n_components
        counts = np.zeros((n, n))

        for i in range(len(labels) - 1):
            counts[labels[i], labels[i + 1]] += 1

        row_sums = counts.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        return counts / row_sums
