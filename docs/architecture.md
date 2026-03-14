# Architecture Overview

## System Architecture

The Stock Regime Detection system follows a modular, pipeline-based architecture designed for production deployment and extensibility.

```
┌─────────────────────────────────────────────────────────────────────────┐
│                          Data Sources                                    │
│  ┌─────────┐  ┌───────────┐  ┌──────────┐  ┌────────────────────────┐  │
│  │   FMP   │  │ Bloomberg │  │ Refinitiv│  │  Other Data Providers  │  │
│  └────┬────┘  └─────┬─────┘  └────┬─────┘  └───────────┬────────────┘  │
└───────┼─────────────┼─────────────┼────────────────────┼───────────────┘
        │             │             │                    │
        └─────────────┴──────┬──────┴────────────────────┘
                             │
┌────────────────────────────▼────────────────────────────────────────────┐
│                        Data Layer                                        │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────────────────┐  │
│  │ BaseLoader   │  │   Universe   │  │     FeatureBuilder           │  │
│  │ (Abstract)   │  │  (Symbols)   │  │ (Returns, Vol, Correlations) │  │
│  └──────────────┘  └──────────────┘  └──────────────────────────────┘  │
└────────────────────────────┬────────────────────────────────────────────┘
                             │
┌────────────────────────────▼────────────────────────────────────────────┐
│                      Indicators Layer                                    │
│  ┌────────────┐  ┌────────────┐  ┌────────────┐  ┌────────────────┐   │
│  │ Volatility │  │   Trend    │  │ Correlation│  │    Liquidity   │   │
│  │ (GARCH, VIX)│ │ (ADX, Hurst)│ │ (Rolling)  │  │  (Amihud, etc.)│   │
│  └────────────┘  └────────────┘  └────────────┘  └────────────────┘   │
└────────────────────────────┬────────────────────────────────────────────┘
                             │
┌────────────────────────────▼────────────────────────────────────────────┐
│                       Models Layer                                       │
│  ┌──────────┐  ┌──────────────────┐  ┌───────────────┐  ┌───────────┐ │
│  │   HMM    │  │ Markov-Switching │  │   Clustering  │  │ Threshold │ │
│  │(Gaussian)│  │   (Hamilton)     │  │(KMeans, GMM)  │  │  (Rules)  │ │
│  └──────────┘  └──────────────────┘  └───────────────┘  └───────────┘ │
│                           │                                              │
│                    ┌──────▼──────┐                                      │
│                    │  Ensemble   │                                      │
│                    │(Combination)│                                      │
│                    └─────────────┘                                      │
└────────────────────────────┬────────────────────────────────────────────┘
                             │
┌────────────────────────────▼────────────────────────────────────────────┐
│                     Pipeline Layer                                       │
│  ┌──────────────────┐          ┌──────────────────┐                    │
│  │ PipelineRunner   │◄────────►│ RegimeScheduler  │                    │
│  │ (Orchestration)  │          │ (Cron/Event)     │                    │
│  └────────┬─────────┘          └──────────────────┘                    │
└───────────┼─────────────────────────────────────────────────────────────┘
            │
┌───────────▼─────────────────────────────────────────────────────────────┐
│                      Output Layer                                        │
│  ┌───────────────┐  ┌───────────────┐  ┌───────────────┐               │
│  │KafkaPublisher │  │ RedisPublisher│  │ FilePublisher │               │
│  └───────────────┘  └───────────────┘  └───────────────┘               │
│                           │                                              │
│                    ┌──────▼──────────┐                                  │
│                    │TradeSizingAdapter│                                 │
│                    │(Downstream API)  │                                 │
│                    └─────────────────┘                                  │
└─────────────────────────────────────────────────────────────────────────┘
```

## Component Responsibilities

### Data Layer (`src/regime_detection/data/`)

| Component | Responsibility |
|-----------|---------------|
| `BaseDataLoader` | Abstract interface for data providers |
| `FMPDataLoader` | Financial Modeling Prep API implementation |
| `Universe` | Define and manage instrument lists |
| `FeatureBuilder` | Transform raw OHLCV into model features |

### Indicators Layer (`src/regime_detection/indicators/`)

| Module | Indicators |
|--------|-----------|
| `volatility.py` | Realized vol, Parkinson, Garman-Klass, GARCH, VIX term structure |
| `trend.py` | ADX, Hurst exponent, MA slope, momentum z-score |
| `correlation.py` | Rolling correlation, avg pairwise, dispersion index |
| `liquidity.py` | Amihud ratio, volume z-score, bid-ask proxy |
| `macro.py` | Yield curve slope, credit spread, PMI diffusion |
| `sentiment.py` | Put/call ratio, bull-bear spread, fund flows |

### Models Layer (`src/regime_detection/models/`)

| Model | Use Case |
|-------|----------|
| `HMMRegimeModel` | Probabilistic state detection, BIC state selection |
| `MarkovSwitchingModel` | Hamilton-style regime switching regression |
| `KMeansRegimeModel` | Unsupervised clustering on indicator space |
| `GMMRegimeModel` | Probabilistic clustering with soft assignments |
| `ThresholdRegimeModel` | Rule-based classification (VIX, vol percentile) |
| `EnsembleRegimeModel` | Weighted combination of multiple models |

### Pipeline Layer (`src/regime_detection/pipeline/`)

- **PipelineRunner**: Orchestrates data → features → indicators → model → output
- **RegimeScheduler**: Cron-based or event-driven scheduling

### Output Layer (`src/regime_detection/output/`)

- **Schema**: Pydantic models for signal payloads
- **Publishers**: Kafka, Redis, File, REST implementations
- **Adapters**: Translate signals to trade-sizing engine format

## Data Flow

1. **Data Ingestion**: Load OHLCV data for universe instruments
2. **Feature Building**: Compute log returns, realized vol, z-scores
3. **Indicator Computation**: Calculate regime-relevant indicators
4. **Model Inference**: Apply fitted model to get regime predictions
5. **Signal Generation**: Create RegimeSignal with confidence and transition probs
6. **Publishing**: Send signal to downstream consumers

## Configuration

Configuration is managed via YAML files with inheritance support:

```yaml
# config/production.yaml
inherits: "default"

model:
  hmm:
    n_iter: 200

output:
  publisher:
    type: "kafka"
    kafka:
      broker: "${KAFKA_BROKER}"
      topic: "regime-signals"
```

## Error Handling

Custom exceptions hierarchy:
- `RegimeDetectionError` (base)
  - `DataError`
  - `ModelFitError`
  - `PublishError`
  - `ConfigurationError`
  - `ValidationError`

## Logging

Structured JSON logging in production, human-readable in development:

```python
logger.info("Pipeline run complete", regime="RISK_ON", confidence=0.85)
```

## Testing

- Unit tests: `tests/unit/`
- Integration tests: `tests/integration/`
- Backtest tests: `tests/backtest/`

Run tests:
```bash
pytest tests/
```
