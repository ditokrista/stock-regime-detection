"""Shared fixtures for regime detection tests."""

from datetime import datetime, timedelta
from typing import Dict

import numpy as np
import pandas as pd
import pytest

from regime_detection.core.config import (
    PipelineConfig,
    ModelConfig,
    FeaturesConfig,
    UniverseConfig,
    OutputConfig,
)
from regime_detection.core.types import RegimeLabel, RegimeSignal


@pytest.fixture
def sample_dates():
    """Generate sample date range."""
    return pd.date_range(
        start="2020-01-01",
        end="2023-12-31",
        freq="B",  # Business days
    )


@pytest.fixture
def synthetic_price_data(sample_dates) -> pd.DataFrame:
    """Generate synthetic OHLCV price data."""
    np.random.seed(42)
    n = len(sample_dates)

    # Generate price series with regime-like behavior
    base_price = 100
    returns = np.zeros(n)

    # Create regime periods
    regime_mask = np.zeros(n, dtype=int)
    regime_mask[:252] = 0  # Risk-on (first year)
    regime_mask[252:504] = 1  # Risk-off (second year)
    regime_mask[504:756] = 2  # Crisis (third year)
    regime_mask[756:] = 0  # Risk-on (fourth year)

    # Generate regime-conditional returns
    for i in range(n):
        if regime_mask[i] == 0:  # Risk-on
            returns[i] = np.random.normal(0.0005, 0.01)
        elif regime_mask[i] == 1:  # Risk-off
            returns[i] = np.random.normal(-0.0002, 0.015)
        elif regime_mask[i] == 2:  # Crisis
            returns[i] = np.random.normal(-0.001, 0.03)

    # Build price series
    prices = base_price * np.exp(np.cumsum(returns))

    # Create OHLCV DataFrame
    df = pd.DataFrame({
        "open": prices * (1 + np.random.uniform(-0.005, 0.005, n)),
        "high": prices * (1 + np.random.uniform(0, 0.02, n)),
        "low": prices * (1 - np.random.uniform(0, 0.02, n)),
        "close": prices,
        "volume": np.random.uniform(1e6, 1e7, n),
    }, index=sample_dates)

    return df


@pytest.fixture
def synthetic_returns(sample_dates) -> pd.Series:
    """Generate synthetic return series."""
    np.random.seed(42)
    returns = pd.Series(
        np.random.normal(0.0005, 0.015, len(sample_dates)),
        index=sample_dates,
    )
    return returns


@pytest.fixture
def synthetic_features(sample_dates) -> pd.DataFrame:
    """Generate synthetic feature DataFrame for model testing."""
    np.random.seed(42)
    n = len(sample_dates)

    # Create regime-like features
    regime = np.zeros(n)
    regime[:252] = 0
    regime[252:504] = 1
    regime[504:756] = 2
    regime[756:] = 0

    df = pd.DataFrame({
        "returns": np.where(regime == 0, np.random.normal(0.001, 0.01, n),
                   np.where(regime == 1, np.random.normal(-0.0005, 0.02, n),
                           np.random.normal(-0.002, 0.04, n))),
        "realized_vol": np.where(regime == 0, np.random.uniform(0.1, 0.2, n),
                        np.where(regime == 1, np.random.uniform(0.2, 0.35, n),
                                np.random.uniform(0.4, 0.8, n))),
        "vol_percentile": np.where(regime == 0, np.random.uniform(10, 40, n),
                          np.where(regime == 1, np.random.uniform(40, 70, n),
                                  np.random.uniform(80, 99, n))),
        "ma_crossover": np.where(regime == 0, 1,
                        np.where(regime == 1, -1, -1)),
        "vix": np.where(regime == 0, np.random.uniform(12, 20, n),
               np.where(regime == 1, np.random.uniform(22, 32, n),
                       np.random.uniform(35, 60, n))),
    }, index=sample_dates)

    return df


@pytest.fixture
def sample_config() -> PipelineConfig:
    """Create sample pipeline configuration."""
    return PipelineConfig(
        model=ModelConfig(type="hmm"),
        features=FeaturesConfig(
            return_window=1,
            vol_window=21,
            zscore_window=252,
        ),
        universe=UniverseConfig(
            equities=["SPY", "QQQ"],
            sectors=["XLF"],
            rates=["TLT"],
            credit=["HYG"],
            volatility=["VIX"],
        ),
        output=OutputConfig(publisher_type="file"),
    )


@pytest.fixture
def sample_signal() -> RegimeSignal:
    """Create sample regime signal."""
    return RegimeSignal(
        timestamp=datetime(2024, 1, 15, 16, 0, 0),
        regime_label=RegimeLabel.RISK_ON,
        confidence=0.85,
        transition_probs={
            RegimeLabel.RISK_ON: 0.7,
            RegimeLabel.RISK_OFF: 0.2,
            RegimeLabel.CRISIS: 0.1,
            RegimeLabel.LOW_VOL: 0.0,
            RegimeLabel.HIGH_VOL: 0.0,
            RegimeLabel.TRANSITION: 0.0,
        },
        model_id="test_model_001",
        metadata={"test": True},
    )


@pytest.fixture
def mock_data_loader(synthetic_price_data):
    """Create mock data loader for testing."""
    from regime_detection.data.loader import BaseDataLoader
    from datetime import date

    class MockDataLoader(BaseDataLoader):
        def __init__(self):
            self.data = {"SPY": synthetic_price_data}

        def get_price_data(self, symbol, start_date, end_date):
            return self.data.get(symbol, synthetic_price_data)

        def get_price_data_batch(self, symbols, start_date, end_date):
            return {s: synthetic_price_data for s in symbols}

        def get_corporate_actions(self, symbol, start_date, end_date):
            return pd.DataFrame()

    return MockDataLoader()
