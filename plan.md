# Stock Regime Detection — Project Scaffolding Plan

## Objective

Create the full directory structure and empty/stub files for a production-grade equity market regime detection system. The system will classify market regimes and publish signals consumed by a downstream trade-sizing engine.

---

## Phase 1: Project Root & Configuration

### 1.1 Root files
- [ ] `pyproject.toml` — Project metadata, dependencies (numpy, pandas, scikit-learn, hmmlearn, statsmodels, arch, pydantic, pyyaml, kafka-python, redis, pytest), build system config
- [ ] `.env.example` — Template with `FMP_API_KEY=`, `REDIS_URL=`, `KAFKA_BROKER=`
- [ ] `.gitignore` — Python defaults + data/, .env, __pycache__, .idea/, notebooks/*.html
- [ ] `README.md` — Project overview, quickstart, architecture summary

### 1.2 Config directory
- [ ] `config/default.yaml` — Default model parameters, feature windows, regime labels
- [ ] `config/production.yaml` — Production overrides (logging level, publisher target)
- [ ] `config/backtest.yaml` — Backtest date ranges, walk-forward settings

---

## Phase 2: Core Infrastructure (`src/regime_detection/core/`)

- [ ] `src/regime_detection/__init__.py` — Package root, version string
- [ ] `src/regime_detection/core/__init__.py`
- [ ] `src/regime_detection/core/types.py` — `RegimeLabel` enum (RISK_ON, RISK_OFF, CRISIS, LOW_VOL, HIGH_VOL, TRANSITION), `RegimeSignal` named tuple
- [ ] `src/regime_detection/core/config.py` — YAML loader → typed dataclass (`ModelConfig`, `PipelineConfig`, `OutputConfig`)
- [ ] `src/regime_detection/core/logging.py` — Structured logger factory (JSON in prod, human-readable in dev)
- [ ] `src/regime_detection/core/exceptions.py` — `RegimeDetectionError`, `DataError`, `ModelFitError`, `PublishError`

---

## Phase 3: Data Layer (`src/regime_detection/data/`)

- [ ] `src/regime_detection/data/__init__.py`
- [ ] `src/regime_detection/data/loader.py` — Refactor existing `data_loader.py` into this module; abstract `BaseDataLoader` with FMP implementation; slots for Bloomberg/Refinitiv adapters
- [ ] `src/regime_detection/data/universe.py` — `Universe` class: define instrument lists (SPY, sector ETFs, VIX, TLT, HYG, DXY, GLD) and benchmark indices
- [ ] `src/regime_detection/data/features.py` — `FeatureBuilder`: compute log returns, rolling realized vol, z-scores, cross-asset return spreads from raw OHLCV

---

## Phase 4: Indicators (`src/regime_detection/indicators/`)

- [ ] `src/regime_detection/indicators/__init__.py`
- [ ] `src/regime_detection/indicators/volatility.py` — Realized vol (Parkinson, Garman-Klass), GARCH(1,1) fit, VIX term structure slope, vol-of-vol
- [ ] `src/regime_detection/indicators/trend.py` — ADX, Hurst exponent, MA slope (50/200), price momentum z-score
- [ ] `src/regime_detection/indicators/correlation.py` — Rolling cross-asset correlation matrix, average pairwise correlation, correlation dispersion index
- [ ] `src/regime_detection/indicators/liquidity.py` — Amihud illiquidity ratio, volume z-score, bid-ask spread proxy (high-low range)
- [ ] `src/regime_detection/indicators/macro.py` — Yield curve slope (10Y-2Y), credit spread (HYG-TLT), PMI diffusion index
- [ ] `src/regime_detection/indicators/sentiment.py` — Put/call ratio, AAII bull-bear spread, equity fund flow z-score

---

## Phase 5: Models (`src/regime_detection/models/`)

- [ ] `src/regime_detection/models/__init__.py`
- [ ] `src/regime_detection/models/base.py` — `BaseRegimeModel(ABC)` with `fit()`, `predict()`, `predict_proba()`, `get_transition_matrix()` interface
- [ ] `src/regime_detection/models/hmm.py` — Gaussian HMM (via hmmlearn): fit on return + vol features, BIC-based state selection (2–5 states)
- [ ] `src/regime_detection/models/markov_switching.py` — Hamilton Markov-Switching regression (via statsmodels `MarkovAutoregression`): switching mean + variance on returns
- [ ] `src/regime_detection/models/kmeans_cluster.py` — K-Means and Gaussian Mixture Model on multi-dimensional indicator space; silhouette-based k selection
- [ ] `src/regime_detection/models/threshold.py` — Rule-based classifier: VIX thresholds, vol percentile bands, MA crossover states; no fitting required
- [ ] `src/regime_detection/models/ensemble.py` — Weighted combination of model outputs; configurable weights or majority-vote; confidence score aggregation

---

## Phase 6: Pipeline & Orchestration (`src/regime_detection/pipeline/`)

- [ ] `src/regime_detection/pipeline/__init__.py`
- [ ] `src/regime_detection/pipeline/runner.py` — `PipelineRunner`: data ingestion → feature build → indicator compute → model inference → output publish; supports single-run and streaming modes
- [ ] `src/regime_detection/pipeline/scheduler.py` — Cron-based or event-driven trigger (market close, intraday); wraps APScheduler or system cron interface

---

## Phase 7: Evaluation (`src/regime_detection/evaluation/`)

- [ ] `src/regime_detection/evaluation/__init__.py`
- [ ] `src/regime_detection/evaluation/metrics.py` — Regime stability (avg duration), transition frequency, concordance between models, regime-conditional Sharpe ratio
- [ ] `src/regime_detection/evaluation/backtest.py` — Walk-forward expanding-window backtester: fit on [0:t], predict t+1; no look-ahead; outputs regime time series
- [ ] `src/regime_detection/evaluation/visualization.py` — Regime overlay on price chart, transition probability heatmaps, feature importance by regime

---

## Phase 8: Output Interface (`src/regime_detection/output/`)

- [ ] `src/regime_detection/output/__init__.py`
- [ ] `src/regime_detection/output/schema.py` — Pydantic `RegimeSignalPayload`: timestamp, regime_label, confidence, transition_probs, model_id, metadata
- [ ] `src/regime_detection/output/publisher.py` — `BasePublisher(ABC)` with `KafkaPublisher`, `RedisPublisher`, `FilePublisher`, `RestPublisher` implementations
- [ ] `src/regime_detection/output/adapters.py` — Adapter translating `RegimeSignalPayload` → trade-sizing engine input contract (position scale factor, vol target multiplier, max exposure caps)

---

## Phase 9: Tests

- [ ] `tests/__init__.py`
- [ ] `tests/conftest.py` — Shared fixtures: synthetic regime data, mock data loader, sample config
- [ ] `tests/unit/__init__.py`
- [ ] `tests/unit/test_features.py` — Feature computation correctness
- [ ] `tests/unit/test_hmm.py` — HMM fit/predict on synthetic 2-state data
- [ ] `tests/unit/test_threshold.py` — Threshold model deterministic output
- [ ] `tests/unit/test_schema.py` — Pydantic schema validation
- [ ] `tests/integration/__init__.py`
- [ ] `tests/integration/test_pipeline.py` — End-to-end pipeline with mock data
- [ ] `tests/integration/test_publisher.py` — Publisher serialization & delivery
- [ ] `tests/backtest/__init__.py`
- [ ] `tests/backtest/test_walk_forward.py` — Walk-forward produces no future leakage

---

## Phase 10: Notebooks & Scripts

- [ ] `notebooks/01_eda_regimes.ipynb` — Exploratory analysis of historical regime patterns
- [ ] `notebooks/02_model_comparison.ipynb` — Side-by-side comparison of HMM, MS, clustering
- [ ] `notebooks/03_signal_analysis.ipynb` — Regime signal quality: stability, turnover, P&L attribution

- [ ] `scripts/run_pipeline.py` — CLI entry point (`python scripts/run_pipeline.py --config config/production.yaml`)
- [ ] `scripts/backtest.py` — Historical backtest runner
- [ ] `scripts/calibrate.py` — Hyperparameter tuning (grid search / Optuna over walk-forward metric)

---

## Phase 11: Documentation

- [ ] `docs/architecture.md` — System diagram, data flow, component responsibilities
- [ ] `docs/regime_definitions.md` — Regime taxonomy, economic rationale, label mapping
- [ ] `docs/integration_guide.md` — How the trade-sizing engine consumes regime signals, API contract, failover behavior

---

## Execution Order

Phases 1–3 first (foundation), then 4–5 in parallel (indicators and models are independent), then 6 (wire together), then 7–8 (validation and output), then 9–11 (tests, notebooks, docs).

## Migration Note

The existing `data_loader.py` will be refactored into `src/regime_detection/data/loader.py`. The original file can be kept temporarily at root for backward compatibility, then removed once the new module is validated.
