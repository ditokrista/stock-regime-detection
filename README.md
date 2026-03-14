# Stock Regime Detection

A production-grade equity market regime detection system that classifies market states and publishes signals for downstream trade-sizing engines.

## Overview

This system identifies market regimes (Risk-On, Risk-Off, Crisis, etc.) using multiple methodologies:
- **Hidden Markov Models (HMM)** - Probabilistic state detection
- **Markov-Switching Models** - Hamilton-style regime switching
- **Clustering Approaches** - K-Means and Gaussian Mixture Models
- **Threshold-Based Rules** - Deterministic rule-based classification

## Architecture

```
┌─────────────┐     ┌──────────────┐     ┌─────────────┐     ┌──────────────┐
│  Data Layer │ ──▶ │  Indicators  │ ──▶ │   Models    │ ──▶ │   Output     │
│  (FMP/API)  │     │  (Vol/Trend) │     │  (HMM/MS)   │     │  (Kafka/Redis)│
└─────────────┘     └──────────────┘     └─────────────┘     └──────────────┘
```

## Quick Start

```bash
# Install dependencies
pip install -e ".[dev]"

# Set up environment
cp .env.example .env
# Edit .env with your API keys

# Run pipeline
python scripts/run_pipeline.py --config config/default.yaml

# Run backtest
python scripts/backtest.py --config config/backtest.yaml
```

## Project Structure

```
stock-regime-detection/
├── config/                 # Configuration files
│   ├── default.yaml        # Default parameters
│   ├── production.yaml     # Production overrides
│   └── backtest.yaml       # Backtest settings
├── src/regime_detection/
│   ├── core/               # Types, config, logging
│   ├── data/               # Data loading and features
│   ├── indicators/         # Technical indicators
│   ├── models/             # Regime detection models
│   ├── pipeline/           # Orchestration
│   ├── evaluation/         # Backtesting and metrics
│   └── output/             # Signal publishing
├── tests/                  # Unit and integration tests
├── notebooks/              # Exploratory analysis
├── scripts/                # CLI entry points
└── docs/                   # Documentation
```

## Regime Taxonomy

| Regime | Description | Characteristics |
|--------|-------------|-----------------|
| RISK_ON | Bull market | Low vol, positive momentum, tight spreads |
| RISK_OFF | Risk aversion | Elevated vol, negative momentum |
| CRISIS | Market stress | Extreme vol, correlation spike, liquidity drain |
| LOW_VOL | Complacency | Subdued volatility, range-bound |
| HIGH_VOL | Uncertainty | Elevated but not crisis-level vol |
| TRANSITION | Regime change | Unstable state, model disagreement |

## Output Contract

Regime signals are published with the following schema:

```json
{
  "timestamp": "2024-01-15T16:00:00Z",
  "regime_label": "RISK_ON",
  "confidence": 0.85,
  "transition_probs": {"RISK_ON": 0.7, "RISK_OFF": 0.2, "CRISIS": 0.1},
  "model_id": "hmm_3state_v2",
  "metadata": {}
}
```

## License

MIT
