"""Tests for HMM regime model."""

import numpy as np
import pandas as pd
import pytest

from regime_detection.models.hmm import HMMRegimeModel
from regime_detection.core.config import HMMConfig


class TestHMMRegimeModel:
    """Tests for HMMRegimeModel class."""

    def test_model_initialization(self):
        """Test model initializes correctly."""
        config = HMMConfig(n_states=3, n_iter=50)
        model = HMMRegimeModel(config=config)

        assert model.config.n_states == 3
        assert model.config.n_iter == 50
        assert not model.is_fitted

    def test_model_fit(self, synthetic_features):
        """Test model fitting."""
        model = HMMRegimeModel(config=HMMConfig(n_states=2, n_iter=10))
        model.fit(synthetic_features)

        assert model.is_fitted
        assert model._metadata is not None
        assert model._metadata.n_samples == len(synthetic_features.dropna())

    def test_model_predict(self, synthetic_features):
        """Test model prediction."""
        model = HMMRegimeModel(config=HMMConfig(n_states=2, n_iter=10))
        model.fit(synthetic_features)

        predictions = model.predict(synthetic_features)

        assert len(predictions) == len(synthetic_features)
        assert set(predictions.dropna().unique()).issubset({0, 1})

    def test_model_predict_proba(self, synthetic_features):
        """Test probability prediction."""
        model = HMMRegimeModel(config=HMMConfig(n_states=2, n_iter=10))
        model.fit(synthetic_features)

        probabilities = model.predict_proba(synthetic_features)

        assert probabilities.shape[1] == 2  # n_states
        assert (probabilities.dropna().sum(axis=1) - 1).abs().max() < 1e-10

    def test_get_transition_matrix(self, synthetic_features):
        """Test transition matrix extraction."""
        model = HMMRegimeModel(config=HMMConfig(n_states=2, n_iter=10))
        model.fit(synthetic_features)

        trans_mat = model.get_transition_matrix()

        assert trans_mat.shape == (2, 2)
        # Rows should sum to 1
        assert np.allclose(trans_mat.sum(axis=1), 1.0)

    def test_bic_state_selection(self, synthetic_features):
        """Test BIC-based state selection."""
        model = HMMRegimeModel(config=HMMConfig(n_iter=10))

        optimal_n = model.select_n_states_by_bic(
            synthetic_features,
            min_states=2,
            max_states=4,
        )

        assert optimal_n in [2, 3, 4]

    def test_insufficient_data_error(self):
        """Test error on insufficient data."""
        model = HMMRegimeModel(config=HMMConfig(n_states=5))

        # Very small dataset
        small_data = pd.DataFrame({
            "returns": np.random.randn(10),
            "vol": np.random.randn(10),
        })

        with pytest.raises(Exception):  # ModelFitError
            model.fit(small_data)

    def test_generate_signal(self, synthetic_features):
        """Test signal generation."""
        model = HMMRegimeModel(config=HMMConfig(n_states=2, n_iter=10))
        model.fit(synthetic_features)

        signal = model.generate_signal(
            synthetic_features,
            timestamp=pd.Timestamp.now(),
        )

        assert signal.model_id == model.model_id
        assert signal.confidence >= 0
        assert signal.confidence <= 1


class TestHMMOnSyntheticRegimes:
    """Test HMM on synthetic regime data."""

    def test_detect_two_regimes(self):
        """Test detection of two distinct regimes."""
        np.random.seed(42)
        n = 500

        # Generate two-regime data
        regime = np.zeros(n, dtype=int)
        regime[:250] = 0  # Low vol regime
        regime[250:] = 1  # High vol regime

        returns = np.where(
            regime == 0,
            np.random.normal(0.001, 0.01, n),
            np.random.normal(-0.0005, 0.03, n),
        )

        features = pd.DataFrame({
            "returns": returns,
            "realized_vol": pd.Series(returns).rolling(21).std().values,
        })

        model = HMMRegimeModel(config=HMMConfig(n_states=2, n_iter=50))
        model.fit(features)

        predictions = model.predict(features)

        # Check that predictions capture regime structure
        # (allowing for some misclassification)
        regime_0_accuracy = (predictions[:200].dropna() == predictions.mode()[0]).mean()
        regime_1_accuracy = (predictions[300:].dropna() != predictions.mode()[0]).mean()

        # At least one regime should be reasonably detected
        assert regime_0_accuracy > 0.5 or regime_1_accuracy > 0.5

    def test_regime_persistence(self):
        """Test that HMM produces persistent regime predictions."""
        np.random.seed(42)
        n = 500

        # Generate persistent regime data
        regime = np.zeros(n, dtype=int)
        for i in range(1, n):
            if np.random.random() < 0.02:  # 2% chance of regime change
                regime[i] = 1 - regime[i - 1]
            else:
                regime[i] = regime[i - 1]

        returns = np.where(
            regime == 0,
            np.random.normal(0.001, 0.01, n),
            np.random.normal(-0.001, 0.03, n),
        )

        features = pd.DataFrame({
            "returns": returns,
            "vol": pd.Series(returns).rolling(21).std().values,
        })

        model = HMMRegimeModel(config=HMMConfig(n_states=2, n_iter=50))
        model.fit(features)

        predictions = model.predict(features)

        # Check persistence (few regime changes)
        changes = predictions.diff().dropna()
        n_changes = (changes != 0).sum()
        max_expected_changes = n * 0.1  # Max 10% changes

        assert n_changes < max_expected_changes
