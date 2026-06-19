# Energy Tracking in the Modular FL Server

This document explains how energy consumption is tracked for client pods during federated learning rounds in the refactored modular architecture.

## Overview

Energy tracking measures the actual energy consumed by client pods during training using **Kepler** (Kubernetes-based Efficient Power Level Exporter) metrics scraped by **Prometheus**. The energy values represent the real power consumption of the pods running on Kubernetes nodes.

## Architecture

### Components

1. **Kepler** - Collects power consumption metrics from Kubernetes pods
2. **Prometheus** - Scrapes and stores Kepler metrics
3. **Server (`energy.py`)** - Queries Prometheus and computes energy per round
4. **MLflow** - Stores energy metrics for analysis

### Data Flow

```
┌─────────────┐
│   Kepler    │ ← Monitors pod energy consumption
└──────┬──────┘
       │ (scrapes every 15s)
       ▼
┌─────────────┐
│ Prometheus  │ ← Stores time-series energy data
└──────┬──────┘
       │ (PromQL queries)
       ▼
┌─────────────┐
│ energy.py   │ ← Computes round energy using increase()
└──────┬──────┘
       │
       ▼
┌─────────────┐
│   MLflow    │ ← Logs energy metrics per round
└─────────────┘
```

## How It Works

### 1. Timestamp Tracking

**When model is pushed to clients:**
```python
# In model_push.py
push_time = time.time()
state.update_agg_state({"round_start_time": push_time})
```

**When client uploads gradients:**
```python
# In endpoints.py (aggregate_weights_handler)
state.update_client_timestamp(client_id, time.time())
```

### 2. Energy Window Computation

**In aggregation.py:**
```python
def compute_client_energy_timestamps(received, round_start_time):
    client_timestamps = {}
    for client_id, _, _, metrics in received:
        end_ts = state.get_client_timestamp(client_id)
        if end_ts and round_start_time > 0:
            # Energy window: model push → gradient upload
            client_timestamps[client_id] = (round_start_time, end_ts)
    return client_timestamps
```

### 3. Prometheus Query

**In energy.py:**
```python
def compute_round_energy(round_id, client_timestamps):
    # Compute round window
    window_start = min(start for start, _ in client_timestamps.values())
    window_end = max(end for _, end in client_timestamps.values())
    window_s = max(ceil(window_end - window_start), MIN_INCREASE_WINDOW_S)
    
    # Query Prometheus using increase() at window_end
    client_promql = _client_increase_promql(window_s)
    client_data = _query_prometheus(client_promql, ts=window_end)
    
    # Parse results
    client_deltas = _parse_client_result(client_data)
```

**PromQL Query Example:**
```promql
sum by (clean_name) (
  label_replace(
    increase(kepler_container_joules_total{
      container_namespace="mlflow",
      pod_name=~"fl-client.*",
      mode="dynamic"
    }[60s]),
    "clean_name",
    "Client-$1-$2",
    "pod_name",
    "fl-client-([a-z]+)-([0-9]+).*"
  )
)
```

### 4. MLflow Logging

**In aggregation.py:**
```python
def run_aggregation():
    # ... after aggregation ...
    
    client_energy_timestamps = compute_client_energy_timestamps(received, round_start_time)
    if client_energy_timestamps:
        energy_data = compute_round_energy(current_round, client_energy_timestamps)
        run_id = mlflow_utils._run_id
        if run_id:
            log_energy_to_mlflow(current_round, run_id, energy_data)
```

## Energy Metrics Logged to MLflow

For each round, the following metrics are logged:

### Aggregate Metrics
- `energy_total_joules` - Total energy (clients + server)
- `energy_server_joules` - Server energy only
- `energy_clients_total_joules` - All clients combined
- `round_training_time_s` - Round duration (wall-clock)

### Per-Client Metrics
- `energy_client_<tier>_<id>_joules` - Energy per client (e.g., `energy_client_mid_3_joules`)
- `training_time_client_<tier>_<id>_s` - Training time per client

## Example Output

```
=== Aggregation for Round 1 ===
  Received gradients from 8 clients
  [MLflow] Logged 15 metrics for round 1
  [Energy] round 1: clients=245.3421J, server=12.5678J, total=257.9099J, 
           round_training_time=45.23s (window=60s)
  [Energy] Logged 25 energy+training_time metrics to MLflow (round 1)
```

## Configuration

### Environment Variables

```bash
# Prometheus configuration
PROMETHEUS_URL=http://prom-prometheus-server.monitoring.svc.cluster.local:80
CONTAINER_NAMESPACE=mlflow
CLIENT_POD_PATTERN=fl-client.*
SERVER_POD_PATTERN=federated-server.*

# Energy mode (dynamic, package, core, dram, etc.)
ENERGY_MODE=dynamic

# Minimum window for increase() queries (must be >= 4x scrape interval)
MIN_INCREASE_WINDOW_S=60
```

### Kepler Metrics

The system uses the `kepler_container_joules_total` counter, which tracks cumulative energy consumption in Joules. The `increase()` function computes the delta over the training window.

## Why `increase()` Instead of Direct Counter Reads?

Using Prometheus `increase()` function provides several advantages:

1. **Handles scrape intervals** - Prometheus scrapes Kepler every 15s, `increase()` interpolates between scrapes
2. **Counter reset handling** - Automatically handles counter resets (pod restarts)
3. **Extrapolation** - Provides accurate estimates even if the window doesn't align with scrape times
4. **Consistency** - Same method used by Grafana dashboards

## Integration with Modular Architecture

### State Management (`state.py`)
- `_client_end_ts` - Tracks when each client finished training
- Thread-safe access via locks

### Aggregation (`aggregation.py`)
- `compute_client_energy_timestamps()` - Builds timestamp map
- `run_aggregation()` - Triggers energy computation and logging

### MLflow Utils (`mlflow_utils.py`)
- `log_round_metrics()` - Logs training metrics
- Energy logging is separate but coordinated

### Energy Module (`energy.py`)
- `compute_round_energy()` - Queries Prometheus and computes energy
- `log_energy_to_mlflow()` - Logs energy metrics to MLflow
- Thread-safe in-memory storage for DRL agent access

## Troubleshooting

### No energy data logged
- Check Prometheus is accessible: `curl $PROMETHEUS_URL/api/v1/query?query=up`
- Verify Kepler is running: `kubectl get pods -n monitoring | grep kepler`
- Check pod name patterns match: `CLIENT_POD_PATTERN` and `SERVER_POD_PATTERN`

### Energy values are zero
- Ensure `MIN_INCREASE_WINDOW_S` is at least 4x Kepler scrape interval
- Check that pods are actually running during the training window
- Verify Kepler is collecting metrics for the namespace

### Timestamps not recorded
- Check that `model_push.py` is setting `round_start_time`
- Verify `endpoints.py` is calling `state.update_client_timestamp()`
- Ensure state module is properly initialized

## Future Enhancements

- Per-component energy breakdown (CPU, DRAM, GPU)
- Energy efficiency metrics (Joules per sample, Joules per accuracy point)
- Real-time energy monitoring endpoint for DRL agents
- Energy-based client selection strategies
