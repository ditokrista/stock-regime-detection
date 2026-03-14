# Regime Definitions

## Regime Taxonomy

The system identifies six distinct market regimes, each with specific characteristics and implications for portfolio positioning.

| Regime | Code | Description | Economic Rationale |
|--------|------|-------------|-------------------|
| **RISK_ON** | 0 | Bull market, growth environment | Strong earnings, accommodative policy, low volatility |
| **RISK_OFF** | 1 | Risk aversion, defensive positioning | Growth concerns, policy uncertainty, elevated vol |
| **CRISIS** | 2 | Market stress, flight to safety | Credit events, recession, systemic risk |
| **LOW_VOL** | 3 | Complacent market, range-bound | Goldilocks economy, central bank support |
| **HIGH_VOL** | 4 | Elevated uncertainty, choppy | Policy transition, geopolitical risk |
| **TRANSITION** | 5 | Regime change in progress | Model disagreement, unstable dynamics |

## Characteristic Indicators

### RISK_ON
- VIX < 18
- Rising equity prices
- Tight credit spreads
- Positive equity-bond correlation (low)
- Strong volume on up-days
- Steep yield curve

### RISK_OFF
- VIX 18-25
- Falling equity prices
- Widening credit spreads
- Negative equity-bond correlation
- Flight to quality (TLT outperforms)
- Flattening yield curve

### CRISIS
- VIX > 35
- Sharp equity drawdowns
- Credit spreads spiking
- Correlations approaching 1
- Liquidity drying up
- Yield curve inversion or steep crash

### LOW_VOL
- VIX < 15
- Range-bound prices
- Compressed spreads
- Low correlation dispersion
- Volume below average
- Central bank put in effect

### HIGH_VOL
- VIX 25-35
- Choppy price action
- Volatile spreads
- Unstable correlations
- High volume
- Policy uncertainty

### TRANSITION
- Model disagreement
- Rapidly changing indicators
- Mixed signals across assets
- Unstable state probabilities

## Historical Examples

### Crisis Periods
- **2008 Financial Crisis**: Lehman collapse, credit freeze
- **2020 COVID Crash**: Rapid volatility spike, liquidity crisis
- **2022 Rate Shock**: Inflation surge, aggressive tightening

### Risk-On Periods
- **2017 Goldilocks**: Low vol, steady growth
- **2021 Post-COVID Recovery**: Stimulus, reopening

### Risk-Off Periods
- **2018 Q4**: Rate hike fears, trade war
- **2022 H1**: Inflation, rate hikes

## Label Mapping

The system uses a consistent integer mapping:

```python
REGIME_LABELS = {
    0: "RISK_ON",
    1: "RISK_OFF",
    2: "CRISIS",
    3: "LOW_VOL",
    4: "HIGH_VOL",
    5: "TRANSITION",
}
```

## Regime Transitions

Typical transition patterns:

```
           RISK_ON  RISK_OFF  CRISIS  LOW_VOL  HIGH_VOL  TRANSITION
RISK_ON       0.95     0.03    0.01     0.01      0.00        0.00
RISK_OFF      0.05     0.85    0.05     0.00      0.05        0.00
CRISIS        0.02     0.10    0.70     0.00      0.18        0.00
LOW_VOL       0.05     0.02    0.00     0.90      0.03        0.00
HIGH_VOL      0.10     0.15    0.10     0.05      0.55        0.05
TRANSITION    0.25     0.25    0.10     0.15      0.15        0.10
```

Key observations:
- RISK_ON is most persistent (high self-transition probability)
- CRISIS can transition to HIGH_VOL or RISK_OFF
- HIGH_VOL often resolves to RISK_ON or RISK_OFF
- TRANSITION is transient by definition

## Implications for Position Sizing

| Regime | Position Scale | Vol Target | Max Exposure |
|--------|---------------|------------|--------------|
| RISK_ON | 1.0x | 1.0x | 100% |
| RISK_OFF | 0.5x | 0.75x | 60% |
| CRISIS | 0.0x | 0.5x | 20% |
| LOW_VOL | 1.2x | 1.1x | 100% |
| HIGH_VOL | 0.7x | 0.85x | 70% |
| TRANSITION | 0.6x | 0.8x | 50% |

## Model Interpretation

Different models may interpret regimes differently:

| Model | Primary Signals |
|-------|----------------|
| HMM | Learns regime structure from returns + vol |
| Threshold | Explicit VIX and vol percentile rules |
| Clustering | Groups similar market conditions |
| Markov-Switching | Regime-dependent mean/variance |

Ensemble approaches combine these perspectives for more robust classification.
