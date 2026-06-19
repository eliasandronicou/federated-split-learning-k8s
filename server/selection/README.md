# Client Selection Dispatcher

This package implements various client selection algorithms for the federated learning server. It acts as the single entry point for all selection strategies used during the training and evaluation phases.

## 📁 Package Structure

```
selection/
├── __init__.py           # Central registry and get_selector() API
├── scoring.py            # Three-layer composite scoring function
├── kalman.py             # Kalman filter state updates
├── confidence.py         # Confidence metrics (coverage, prediction, rank)
├── straggler.py          # Straggler detection and latency-veto filters
├── latency.py            # Hardware-aware latency modeling
├── finalize.py           # Shared post-selection finalization
└── variants/             # Implementations of selection strategies
    ├── basic.py          # Legacy heuristics (all, odd_even, loss, time, energy)
    ├── oracle.py         # Variant A (Oracle baseline)
    ├── adaptive_m.py     # Variant B (Proposed Adaptive-M algorithm)
    ├── random_m.py       # Variant C (Random lower-bound baseline)
    └── random_adaptive_m.py # Variant D (Random-Adaptive Hybrid)
```

## 🧠 Core Components

### `scoring.py`
The composite scoring engine uses a three-layer architecture:
1. **System constraints**: Hard veto pre-filter based on battery, bandwidth, TX power, and memory.
2. **Statistical utility**: $U_{stat} = w_{dl} \cdot \Delta L_{norm} + w_{gn} \cdot \|g\|_{norm} + w_{res} \cdot e_{norm}$
3. **UCB explore-exploit**: $Score = U_{stat} + c \cdot \sqrt{\ln(t) / N_i}$

### `kalman.py`
Maintains per-client score estimates ($\hat{S}$) with uncertainty ($P$) and process noise ($Q$). It updates dynamically as clients participate and passively decays their expected scores when unqueried.

### `latency.py` & `straggler.py`
Models the physical training time based on gradient size, FLOPs, battery levels, and memory capacities. Drops clients that significantly lag behind the dynamic score floor or latency median.

## 🔬 Experimental Variants

The research evaluates the proposed Adaptive-M algorithm against several bounds:

### Variant A: Oracle Baseline (`oracle.py`)
Queries **all** registered clients ($N$) in the system, computes their precise composite scores based on true local state, and selects the optimal top-$K$ clients. Represents the maximum achievable utility but has an unscalable $O(N)$ query overhead.

### Variant B: Adaptive-M (`adaptive_m.py`)
The main proposed algorithm. It dynamically tunes the query pool size ($M$) based on system confidence ($C$). It leverages a Kalman filter to retain high-performing clients without querying them, and uses UCB sampling to discover challengers. Post-query, it strictly filters stragglers before final selection.

### Variant C: Random Baseline (`random_m.py`)
Queries a fixed random fraction ($M_{fixed}$) of clients, computes their scores, and selects the top-$K$ out of this limited pool. Acts as a scalable lower-bound baseline.

### Variant D: Random-Adaptive Hybrid (`random_adaptive_m.py`)
A hybrid approach to test the efficacy of the straggler-dropping logic in isolation. It queries a fixed random fraction ($M_{fixed}$) of clients uniformly, then applies the dynamic score-gap and latency-veto straggler filters from Adaptive-M.
