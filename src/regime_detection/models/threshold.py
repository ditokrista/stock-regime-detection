"""Threshold-based regime classification model."""

from typing import Dict, Optional, Any, List

import numpy as np
import pandas as pd

from regime_detection.core.config import ThresholdConfig
from regime_detection.core.types import RegimeLabel
from regime_detection.core.logging import get_logger
from regime_detection.models.base import BaseRegimeModel, ModelMetadata

logger = get_logger(__name__)


class ThresholdRegimeModel(BaseRegimeModel):
    """Rule-based regime classifier using predefined thresholds.

    Deterministic classification based on indicator thresholds:
    - VIX levels
    - Volatility percentiles
    - Moving average crossovers

    No fitting required - rules are predefined.
    """

    # Default threshold mappings
    VIX_THRESHOLDS = {
        "low_vol": 15,
        "normal": 20,
        "elevated": 25,
        "risk_off": 30,
        "crisis": 35,
    }

    VOL_PERCENTILE_THRESHOLDS = {
        "low": 20,
        "normal": 50,
        "high": 80,
    }

    def __init__(
        self,
        config: Optional[ThresholdConfig] = None,
        model_id: Optional[str] = None,
    ):
        """Initialize threshold model.

        Args:
            config: Threshold configuration
            model_id: Unique model identifier
        """
        super().__init__(model_id)
        self.config = config or ThresholdConfig()
        self._transition_matrix: Optional[np.ndarray] = None
        self._regime_counts: Dict[int, int] = {}

    def fit(
        self,
        X: pd.DataFrame,
        y: Optional[pd.Series] = None,
        **kwargs,
    ) -> "ThresholdRegimeModel":
        """Threshold model requires no fitting.

        This method validates input features and computes transition matrix
        from historical classifications.

        Args:
            X: Feature DataFrame (must contain 'vix' column)
            y: Ignored

        Returns:
            Self (no actual fitting)
        """
        logger.info("Configuring threshold model (no fitting required)")

        # Predict regimes to estimate transition matrix
        regimes = self.predict(X)

        # Count regimes
        self._regime_counts = regimes.value_counts().to_dict()

        # Estimate transition matrix
        self._transition_matrix = self._estimate_transition_matrix(regimes.values)

        self._is_fitted = True
        self._metadata = ModelMetadata(
            model_type="Threshold",
            model_id=self.model_id,
            fit_date=pd.Timestamp.now().isoformat(),
            n_samples=len(X),
            n_features=X.shape[1],
            params={
                "vix_risk_off": self.config.vix_risk_off,
                "vix_crisis": self.config.vix_crisis,
                "vol_percentile_high": self.config.vol_percentile_high,
                "vol_percentile_low": self.config.vol_percentile_low,
            },
            metrics={"regime_distribution": self._regime_counts},
        )

        logger.info(
            "Threshold model configured",
            regime_counts=self._regime_counts,
        )

        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        """Classify regime based on thresholds.

        Args:
            X: Feature DataFrame with columns:
               - 'vix': VIX level
               - 'vol_percentile': Volatility percentile (optional)
               - 'ma_crossover': MA crossover signal (optional)

        Returns:
            Series of regime labels (int)
        """
        regimes = pd.Series(index=X.index, dtype=int)

        for idx, row in X.iterrows():
            regime = self._classify_row(row)
            regimes.loc[idx] = regime

        return regimes

    def predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        """Get deterministic probabilities.

        Since threshold model is deterministic, probability is 1.0 for
        predicted class and 0.0 for others.

        Args:
            X: Feature DataFrame

        Returns:
            DataFrame of probabilities
        """
        predictions = self.predict(X)
        n_regimes = 6  # Number of possible regimes

        probs = np.zeros((len(X), n_regimes))
        for i, pred in enumerate(predictions):
            probs[i, int(pred)] = 1.0

        return pd.DataFrame(
            probs,
            index=X.index,
            columns=[f"regime_{i}" for i in range(n_regimes)],
        )

    def get_transition_matrix(self) -> np.ndarray:
        """Get estimated transition probability matrix."""
        if self._transition_matrix is None:
            raise ValueError("Model must be fitted first")
        return self._transition_matrix.copy()

    def get_n_regimes(self) -> int:
        """Get number of regimes."""
        return 6  # RISK_ON, RISK_OFF, CRISIS, LOW_VOL, HIGH_VOL, TRANSITION

    def _classify_row(self, row: pd.Series) -> int:
        """Classify a single observation.

        Returns regime as integer:
        0: RISK_ON
        1: RISK_OFF
        2: CRISIS
        3: LOW_VOL
        4: HIGH_VOL
        5: TRANSITION
        """
        vix = row.get("vix", np.nan)

        # Primary classification based on VIX
        if pd.notna(vix):
            if vix >= self.config.vix_crisis:
                return 2  # CRISIS
            elif vix >= self.config.vix_risk_off:
                return 1  # RISK_OFF
            elif vix < 15:
                return 3  # LOW_VOL

        # Volatility percentile classification
        vol_pct = row.get("vol_percentile", np.nan)
        if pd.notna(vol_pct):
            if vol_pct >= self.config.vol_percentile_high:
                return 4  # HIGH_VOL
            elif vol_pct <= self.config.vol_percentile_low:
                return 3  # LOW_VOL

        # MA crossover for trend
        ma_cross = row.get("ma_crossover", np.nan)
        if pd.notna(ma_cross):
            if ma_cross > 0:
                return 0  # RISK_ON (bullish)
            elif ma_cross < 0:
                return 1  # RISK_OFF (bearish)

        # Default to RISK_ON
        return 0

    def _estimate_transition_matrix(self, regimes: np.ndarray) -> np.ndarray:
        """Estimate transition matrix from regime sequence."""
        n = 6
        counts = np.zeros((n, n))

        for i in range(len(regimes) - 1):
            if pd.notna(regimes[i]) and pd.notna(regimes[i + 1]):
                counts[int(regimes[i]), int(regimes[i + 1])] += 1

        # Normalize rows
        row_sums = counts.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        return counts / row_sums

    def get_threshold_summary(self) -> Dict[str, Any]:
        """Get summary of threshold rules.

        Returns:
            Dictionary of threshold rules
        """
        return {
            "vix_thresholds": {
                "crisis": f"VIX >= {self.config.vix_crisis}",
                "risk_off": f"VIX >= {self.config.vix_risk_off}",
                "low_vol": "VIX < 15",
            },
            "vol_percentile_thresholds": {
                "high_vol": f"Percentile >= {self.config.vol_percentile_high}",
                "low_vol": f"Percentile <= {self.config.vol_percentile_low}",
            },
            "regime_mapping": {
                0: "RISK_ON",
                1: "RISK_OFF",
                2: "CRISIS",
                3: "LOW_VOL",
                4: "HIGH_VOL",
                5: "TRANSITION",
            },
        }


def classify_regime_from_vix(
    vix: float,
    vix_3m: Optional[float] = None,
    thresholds: Optional[Dict[str, float]] = None,
) -> RegimeLabel:
    """Convenience function to classify regime from VIX.

    Args:
        vix: Current VIX level
        vix_3m: 3-month VIX (optional, for term structure)
        thresholds: Custom thresholds

    Returns:
        RegimeLabel
    """
    thresh = thresholds or {
        "low": 15,
        "normal": 20,
        "elevated": 25,
        "risk_off": 30,
        "crisis": 35,
    }

    if vix >= thresh["crisis"]:
        return RegimeLabel.CRISIS
    elif vix >= thresh["risk_off"]:
        return RegimeLabel.RISK_OFF
    elif vix >= thresh["elevated"]:
        return RegimeLabel.HIGH_VOL
    elif vix >= thresh["normal"]:
        return RegimeLabel.RISK_ON
    else:
        return RegimeLabel.LOW_VOL
