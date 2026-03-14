"""Configuration management for regime detection system."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Any
import os

import yaml


@dataclass
class HMMConfig:
    """Hidden Markov Model configuration."""

    n_states: int = 3
    covariance_type: str = "full"
    n_iter: int = 100
    random_state: int = 42


@dataclass
class MarkovSwitchingConfig:
    """Markov-Switching Model configuration."""

    n_regimes: int = 2
    switching_variance: bool = True
    switching_trend: bool = True


@dataclass
class KMeansConfig:
    """K-Means clustering configuration."""

    n_clusters: int = 4
    n_init: int = 10
    random_state: int = 42


@dataclass
class ThresholdConfig:
    """Threshold-based classifier configuration."""

    vix_risk_off: float = 25.0
    vix_crisis: float = 35.0
    vol_percentile_high: float = 80.0
    vol_percentile_low: float = 20.0


@dataclass
class ModelConfig:
    """Model configuration container."""

    type: str = "hmm"
    hmm: HMMConfig = field(default_factory=HMMConfig)
    markov_switching: MarkovSwitchingConfig = field(default_factory=MarkovSwitchingConfig)
    kmeans: KMeansConfig = field(default_factory=KMeansConfig)
    threshold: ThresholdConfig = field(default_factory=ThresholdConfig)


@dataclass
class FeaturesConfig:
    """Feature engineering configuration."""

    return_window: int = 1
    vol_window: int = 21
    zscore_window: int = 252
    correlation_window: int = 63
    momentum_window: int = 20


@dataclass
class UniverseConfig:
    """Instrument universe configuration."""

    equities: List[str] = field(default_factory=lambda: ["SPY", "QQQ", "IWM", "EEM"])
    sectors: List[str] = field(default_factory=lambda: ["XLF", "XLK", "XLE", "XLV"])
    rates: List[str] = field(default_factory=lambda: ["TLT", "IEF", "SHY"])
    credit: List[str] = field(default_factory=lambda: ["HYG", "LQD"])
    volatility: List[str] = field(default_factory=lambda: ["VIX", "VIX3M", "VVIX"])
    commodities: List[str] = field(default_factory=lambda: ["GLD", "USO"])
    forex: List[str] = field(default_factory=lambda: ["DXY"])


@dataclass
class LoggingConfig:
    """Logging configuration."""

    level: str = "INFO"
    format: str = "json"
    structured: bool = False


@dataclass
class OutputConfig:
    """Output publisher configuration."""

    publisher_type: str = "file"
    kafka_broker: Optional[str] = None
    kafka_topic: str = "regime-signals"
    redis_url: Optional[str] = None
    redis_channel: str = "regime:signals"
    file_path: str = "output/signals.jsonl"


@dataclass
class PipelineConfig:
    """Complete pipeline configuration."""

    model: ModelConfig = field(default_factory=ModelConfig)
    features: FeaturesConfig = field(default_factory=FeaturesConfig)
    universe: UniverseConfig = field(default_factory=UniverseConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    regime_labels: Dict[int, str] = field(
        default_factory=lambda: {
            0: "RISK_ON",
            1: "RISK_OFF",
            2: "CRISIS",
            3: "LOW_VOL",
            4: "HIGH_VOL",
            5: "TRANSITION",
        }
    )


def _deep_merge(base: Dict, override: Dict) -> Dict:
    """Deep merge two dictionaries."""
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _substitute_env_vars(config: Dict) -> Dict:
    """Substitute environment variables in configuration values."""
    result = {}
    for key, value in config.items():
        if isinstance(value, str) and value.startswith("${") and value.endswith("}"):
            env_var = value[2:-1]
            result[key] = os.environ.get(env_var, "")
        elif isinstance(value, dict):
            result[key] = _substitute_env_vars(value)
        else:
            result[key] = value
    return result


def load_config(config_path: str) -> PipelineConfig:
    """Load configuration from YAML file with inheritance support."""
    path = Path(config_path)

    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(path) as f:
        config_dict = yaml.safe_load(f)

    # Handle inheritance
    if "inherits" in config_dict:
        parent_path = path.parent / config_dict.pop("inherits")
        if parent_path.exists():
            with open(parent_path) as f:
                parent_config = yaml.safe_load(f)
            config_dict = _deep_merge(parent_config, config_dict)

    # Substitute environment variables
    config_dict = _substitute_env_vars(config_dict)

    return _dict_to_config(config_dict)


def _dict_to_config(d: Dict[str, Any]) -> PipelineConfig:
    """Convert dictionary to typed configuration objects."""
    model_cfg = d.get("model", {})
    features_cfg = d.get("features", {})
    universe_cfg = d.get("universe", {})
    logging_cfg = d.get("logging", {})
    output_cfg = d.get("output", {}).get("publisher", {})

    return PipelineConfig(
        model=ModelConfig(
            type=model_cfg.get("type", "hmm"),
            hmm=HMMConfig(**model_cfg.get("hmm", {})),
            markov_switching=MarkovSwitchingConfig(**model_cfg.get("markov_switching", {})),
            kmeans=KMeansConfig(**model_cfg.get("kmeans", {})),
            threshold=ThresholdConfig(**model_cfg.get("threshold", {})),
        ),
        features=FeaturesConfig(**features_cfg),
        universe=UniverseConfig(**universe_cfg),
        logging=LoggingConfig(**logging_cfg),
        output=OutputConfig(
            publisher_type=output_cfg.get("type", "file"),
            kafka_broker=output_cfg.get("kafka", {}).get("broker"),
            kafka_topic=output_cfg.get("kafka", {}).get("topic", "regime-signals"),
            redis_url=output_cfg.get("redis", {}).get("url"),
            redis_channel=output_cfg.get("redis", {}).get("channel", "regime:signals"),
            file_path=output_cfg.get("file", {}).get("path", "output/signals.jsonl"),
        ),
        regime_labels=d.get("regime_labels", {}),
    )
