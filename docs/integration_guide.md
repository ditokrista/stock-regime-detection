# Integration Guide

## Trade-Sizing Engine Integration

This guide explains how the trade-sizing engine consumes regime signals.

### Signal Contract

The regime detection system publishes signals with the following schema:

```json
{
  "timestamp": "2024-01-15T16:00:00Z",
  "regime_label": "RISK_ON",
  "confidence": 0.85,
  "transition_probs": {
    "risk_on": 0.70,
    "risk_off": 0.20,
    "crisis": 0.10,
    "low_vol": 0.0,
    "high_vol": 0.0,
    "transition": 0.0
  },
  "model_id": "hmm_3state_v2",
  "signal_quality": "HIGH",
  "model_agreement": 0.92,
  "metadata": {}
}
```

### Trade-Sizing Input

The `TradeSizingAdapter` translates regime signals into actionable parameters:

```python
from regime_detection.output.adapters import TradeSizingAdapter
from regime_detection.output.schema import RegimeSignalPayload

# Initialize adapter
adapter = TradeSizingAdapter(
    confidence_weighting=True,
    min_confidence_threshold=0.5,
)

# Adapt signal
trade_sizing_input = adapter.adapt(signal_payload)

# Result contains:
# - position_scale_factor: 0.0 to 2.0
# - vol_target_multiplier: 0.5 to 2.0
# - max_exposure_cap: 0.0 to 1.0
# - confidence: original signal confidence
```

### Regime-to-Parameters Mapping

Default mappings (configurable):

| Regime | Position Scale | Vol Target | Max Exposure |
|--------|---------------|------------|--------------|
| RISK_ON | 1.0 | 1.0 | 1.0 |
| RISK_OFF | 0.5 | 0.75 | 0.6 |
| CRISIS | 0.0 | 0.5 | 0.2 |
| LOW_VOL | 1.2 | 1.1 | 1.0 |
| HIGH_VOL | 0.7 | 0.85 | 0.7 |
| TRANSITION | 0.6 | 0.8 | 0.5 |

## Publishing Mechanisms

### Kafka

```yaml
output:
  publisher:
    type: kafka
    kafka:
      broker: "kafka://localhost:9092"
      topic: "regime-signals"
      acks: "all"
```

Consumer example:
```python
from kafka import KafkaConsumer
import json

consumer = KafkaConsumer(
    'regime-signals',
    bootstrap_servers=['localhost:9092'],
    value_deserializer=lambda m: json.loads(m.decode('utf-8')),
)

for message in consumer:
    signal = message.value
    # Process signal...
```

### Redis Pub/Sub

```yaml
output:
  publisher:
    type: redis
    redis:
      url: "redis://localhost:6379/0"
      channel: "regime:signals"
```

Subscriber example:
```python
import redis
import json

r = redis.from_url("redis://localhost:6379/0")
pubsub = r.pubsub()
pubsub.subscribe("regime:signals")

for message in pubsub.listen():
    if message['type'] == 'message':
        signal = json.loads(message['data'])
        # Process signal...
```

### REST Webhook

```yaml
output:
  publisher:
    type: rest
    rest:
      endpoint: "https://your-api.com/regime-signals"
      api_key: "${API_KEY}"
```

## Failover Behavior

### No Signal Received

If no signal is received within the expected interval:
1. Default to RISK_OFF regime
2. Apply conservative position scaling (0.5x)
3. Log warning for monitoring

### Low Confidence Signal

When confidence < 0.6:
1. Reduce position scaling proportionally
2. Flag for human review
3. Consider ensemble disagreement

### Model Disagreement

When ensemble models disagree (agreement < 0.5):
1. Classify as TRANSITION
2. Apply conservative parameters
3. Expect potential regime change

## API Reference

### RegimeSignalPayload

```python
class RegimeSignalPayload(BaseModel):
    timestamp: datetime
    regime_label: str  # "RISK_ON", "RISK_OFF", etc.
    confidence: float  # 0.0 to 1.0
    model_id: str
    transition_probs: RegimeTransitionProbs
    metadata: dict
    signal_quality: Optional[str]  # "HIGH", "MEDIUM", "LOW"
    model_agreement: Optional[float]  # 0.0 to 1.0
```

### TradeSizingInput

```python
class TradeSizingInput(BaseModel):
    timestamp: datetime
    regime: str
    position_scale_factor: float  # 0.0 to 2.0
    vol_target_multiplier: float  # 0.5 to 2.0
    max_exposure_cap: float  # 0.0 to 1.0
    confidence: float
    metadata: dict
```

## Example Integration

```python
from regime_detection.output.adapters import TradeSizingAdapter
from regime_detection.output.schema import RegimeSignalPayload

# Initialize
adapter = TradeSizingAdapter()

# In your signal processing loop:
def on_signal_received(signal_json: dict):
    # Parse signal
    payload = RegimeSignalPayload(**signal_json)

    # Adapt to trade-sizing format
    trade_params = adapter.adapt(payload)

    # Apply to portfolio
    apply_position_scaling(trade_params.position_scale_factor)
    set_vol_target(trade_params.vol_target_multiplier * base_vol_target)
    cap_exposure(trade_params.max_exposure_cap)

    # Log for audit
    log_regime_decision(
        regime=payload.regime_label,
        confidence=payload.confidence,
        scaling=trade_params.position_scale_factor,
    )
```

## Monitoring

### Key Metrics

- Signal frequency (expected: daily at market close)
- Confidence distribution
- Regime distribution over time
- Latency from data to signal
- Publisher health

### Alerts

- No signal received in 24 hours
- Confidence consistently < 0.5
- Publisher failures
- Model fit failures

### Dashboards

Recommended dashboard panels:
1. Current regime with confidence
2. Regime history (last 30 days)
3. Transition probability heatmap
4. Signal quality trend
5. Publisher status
