"""Tests for feature computation."""

import numpy as np
import pandas as pd
import pytest

from regime_detection.data.features import FeatureBuilder, FeatureSet


class TestFeatureBuilder:
    """Tests for FeatureBuilder class."""

    def test_compute_returns(self, synthetic_price_data):
        """Test log return computation."""
        builder = FeatureBuilder()
        price_data = {"SPY": synthetic_price_data}

        features = builder.build_features(price_data)

        assert isinstance(features, FeatureSet)
        assert "SPY" in features.returns.columns
        assert not features.returns["SPY"].isna().all()

        # Check return properties
        spy_returns = features.returns["SPY"].dropna()
        assert spy_returns.mean() < 0.1  # Daily returns should be small
        assert spy_returns.std() < 0.1

    def test_compute_realized_vol(self, synthetic_price_data):
        """Test realized volatility computation."""
        builder = FeatureBuilder()
        price_data = {"SPY": synthetic_price_data}

        features = builder.build_features(price_data)

        assert "SPY" in features.realized_vol.columns
        assert features.realized_vol["SPY"].max() < 2.0  # Max 200% annualized vol
        assert features.realized_vol["SPY"].min() >= 0

    def test_compute_z_scores(self, synthetic_price_data):
        """Test z-score computation."""
        builder = FeatureBuilder()
        price_data = {"SPY": synthetic_price_data}

        features = builder.build_features(price_data)

        assert "SPY" in features.z_scores.columns

        # Z-scores should have mean ~0 and std ~1
        zscore = features.z_scores["SPY"].dropna()
        if len(zscore) > 100:
            assert abs(zscore.mean()) < 0.5
            assert 0.5 < zscore.std() < 1.5

    def test_compute_cross_asset_spreads(self, synthetic_price_data):
        """Test cross-asset spread computation."""
        builder = FeatureBuilder()

        # Create multiple asset data
        price_data = {
            "SPY": synthetic_price_data,
            "TLT": synthetic_price_data * 0.5,
            "HYG": synthetic_price_data * 0.8,
            "QQQ": synthetic_price_data * 1.2,
            "IWM": synthetic_price_data * 0.9,
            "LQD": synthetic_price_data * 0.7,
        }

        features = builder.build_features(price_data)

        assert not features.cross_asset_spreads.empty
        assert "equity_rates_spread" in features.cross_asset_spreads.columns

    def test_feature_set_metadata(self, synthetic_price_data):
        """Test feature set metadata."""
        builder = FeatureBuilder()
        price_data = {"SPY": synthetic_price_data}

        features = builder.build_features(price_data, benchmark="SPY")

        assert features.metadata["benchmark"] == "SPY"
        assert features.metadata["vol_window"] == 21

    def test_custom_config(self, synthetic_price_data):
        """Test feature builder with custom configuration."""
        from regime_detection.core.config import FeaturesConfig

        config = FeaturesConfig(
            return_window=1,
            vol_window=10,
            zscore_window=100,
        )

        builder = FeatureBuilder(config=config)
        price_data = {"SPY": synthetic_price_data}

        features = builder.build_features(price_data)

        assert features.metadata["vol_window"] == 10
        assert features.metadata["zscore_window"] == 100


class TestFeatureCorrectness:
    """Test correctness of feature calculations."""

    def test_return_calculation_accuracy(self):
        """Verify log return calculation is correct."""
        # Create simple price series
        prices = pd.Series([100, 101, 99, 102, 105])
        expected_returns = np.log(prices / prices.shift(1))

        builder = FeatureBuilder()

        # Create DataFrame
        df = pd.DataFrame({"close": prices})
        price_data = {"TEST": df}

        features = builder.build_features(price_data)
        actual_returns = features.returns["TEST"].dropna()
        expected = expected_returns.dropna()

        pd.testing.assert_series_equal(
            actual_returns.reset_index(drop=True),
            expected.reset_index(drop=True),
            check_names=False,
            rtol=1e-10,
        )

    def test_volatility_annualization(self):
        """Verify volatility is properly annualized."""
        # Create constant volatility returns
        np.random.seed(42)
        daily_std = 0.02
        returns = pd.Series(np.random.normal(0, daily_std, 1000))

        builder = FeatureBuilder()
        price_data = {"TEST": pd.DataFrame({"close": 100 * (1 + returns).cumprod()})}

        features = builder.build_features(price_data)
        annualized_vol = features.realized_vol["TEST"].dropna().mean()

        # Should be approximately daily_std * sqrt(252)
        expected_vol = daily_std * np.sqrt(252)

        assert abs(annualized_vol - expected_vol) < 0.05

    def test_empty_data_handling(self):
        """Test handling of empty or sparse data."""
        builder = FeatureBuilder()

        # Empty DataFrame
        empty_df = pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        price_data = {"EMPTY": empty_df}

        # Should not raise error
        features = builder.build_features(price_data)
        assert features.returns.empty or features.returns["EMPTY"].isna().all()
