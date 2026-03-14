"""Technical indicators for regime detection."""

from regime_detection.indicators.volatility import (
    compute_realized_vol,
    compute_parkinson_vol,
    compute_garman_klass_vol,
    fit_garch,
    compute_vol_term_structure,
)
from regime_detection.indicators.trend import (
    compute_adx,
    compute_hurst_exponent,
    compute_ma_slope,
    compute_momentum_zscore,
)
from regime_detection.indicators.correlation import (
    compute_rolling_correlation,
    compute_avg_pairwise_correlation,
    compute_correlation_dispersion,
)
from regime_detection.indicators.liquidity import (
    compute_amihud_illiquidity,
    compute_volume_zscore,
    compute_bid_ask_proxy,
)
from regime_detection.indicators.macro import (
    compute_yield_curve_slope,
    compute_credit_spread,
    compute_pmi_diffusion,
)
from regime_detection.indicators.sentiment import (
    compute_put_call_ratio,
    compute_bull_bear_spread,
    compute_fund_flow_zscore,
)

__all__ = [
    # Volatility
    "compute_realized_vol",
    "compute_parkinson_vol",
    "compute_garman_klass_vol",
    "fit_garch",
    "compute_vol_term_structure",
    # Trend
    "compute_adx",
    "compute_hurst_exponent",
    "compute_ma_slope",
    "compute_momentum_zscore",
    # Correlation
    "compute_rolling_correlation",
    "compute_avg_pairwise_correlation",
    "compute_correlation_dispersion",
    # Liquidity
    "compute_amihud_illiquidity",
    "compute_volume_zscore",
    "compute_bid_ask_proxy",
    # Macro
    "compute_yield_curve_slope",
    "compute_credit_spread",
    "compute_pmi_diffusion",
    # Sentiment
    "compute_put_call_ratio",
    "compute_bull_bear_spread",
    "compute_fund_flow_zscore",
]
