# Metrics Sidecar for FL Clients

## Overview

The metrics sidecar provides dynamic resource monitoring for federated learning clients using a shared `emptyDir` volume. It supports two modes:

- **Simulation Mode** (default): Generates realistic metrics with temporal patterns
- **Real Mode**: Fetches metrics from actual device endpoints

## Architecture

```
┌─────────────────────────────────────┐
│           Pod                       │
│  ┌──────────────┐  ┌─────────────┐ │
│  │ FL Client    │  │  Metrics    │ │
│  │ (main)       │  │  Sidecar    │ │
│  │              │  │             │ │
│  │ Reads from:  │  │ Writes to:  │ │
│  │ device.json  │  │ device.json │ │
│  └──────┬───────┘  └──────┬──────┘ │
│         │                 │        │
│         └────────┬────────┘        │
│                  │                 │
│         /var/metrics (emptyDir)    │
│              device.json           │
└─────────────────────────────────────┘
```

## Building the Sidecar Image

```bash
cd sidecar
docker build -t fl-metrics-sidecar:latest .
```

## Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `METRICS_FILE` | `/var/metrics/device.json` | Path to metrics file |
| `UPDATE_INTERVAL` | `5` | Update interval in seconds |
| `MODE` | `simulate` | Mode: `simulate` or `real` |
| `DEVICE_TIER` | `mid` | Tier for simulation: `low`, `mid`, `high` |
| `DEVICE_METRICS_URL` | - | Endpoint for real mode (required if MODE=real) |

### Simulation Mode

Generates realistic metrics with:
- Temporal trends (gradual CPU/memory changes)
- Random noise
- Occasional spikes (2% probability)
- Battery drain simulation

**Tier Configurations:**

| Tier | CPU Capacity | Memory Capacity | Battery Range |
|------|--------------|-----------------|---------------|
| Low  | 0.5 cores    | 2 GB            | 30-90%        |
| Mid  | 2.0 cores    | 4 GB            | 40-95%        |
| High | 4.0 cores    | 8 GB            | 50-100%       |

### Real Mode

Fetches metrics from a device endpoint. The endpoint must return JSON with:

```json
{
  "cpu_capacity_cores": 2.0,
  "cpu_used_cores": 0.8,
  "mem_capacity_bytes": 4294967296,
  "mem_used_bytes": 1073741824,
  "battery_level": 85.0
}
```

## Deployment Example

```yaml
spec:
  volumes:
    - name: metrics-volume
      emptyDir: {}
  containers:
    - name: fl-client
      volumeMounts:
        - name: metrics-volume
          mountPath: /var/metrics
      env:
        - name: METRICS_FILE
          value: "/var/metrics/device.json"
    
    - name: metrics-sidecar
      image: fl-metrics-sidecar:latest
      volumeMounts:
        - name: metrics-volume
          mountPath: /var/metrics
      env:
        - name: MODE
          value: "simulate"
        - name: DEVICE_TIER
          value: "mid"
        - name: UPDATE_INTERVAL
          value: "5"
      resources:
        requests:
          cpu: "5m"
          memory: "20Mi"
        limits:
          cpu: "10m"
          memory: "50Mi"
```

## Resource Usage

The sidecar is extremely lightweight:
- **CPU**: 5m request, 10m limit
- **Memory**: 20Mi request, 50Mi limit
- **Storage**: ~1KB for metrics file (emptyDir)

## Metrics File Format

```json
{
  "cpu_capacity_cores": 2.0,
  "cpu_used_cores": 0.85,
  "mem_capacity_bytes": 4294967296,
  "mem_used_bytes": 1258291200,
  "battery_level": 72.5,
  "timestamp": 1710367200.123
}
```

## Client Integration

The FL client automatically reads from the metrics file:

```python
def _get_current_status() -> dict:
    metrics_file = os.getenv("METRICS_FILE", "/var/metrics/device.json")
    
    if os.path.exists(metrics_file):
        with open(metrics_file, "r") as f:
            return json.load(f)
    
    # Fallback to environment variables
    return {...}
```

## Switching Modes

### To Real Mode

Update the deployment:

```yaml
- name: metrics-sidecar
  env:
    - name: MODE
      value: "real"
    - name: DEVICE_METRICS_URL
      value: "http://device-monitor:8080/metrics"
```

### To Simulation Mode

```yaml
- name: metrics-sidecar
  env:
    - name: MODE
      value: "simulate"
    - name: DEVICE_TIER
      value: "low"  # or "mid", "high"
```

## Benefits

✅ **Minimal RAM**: Uses shared emptyDir (in-memory), no persistent storage  
✅ **Dynamic Updates**: Metrics change over time (every 5s by default)  
✅ **Event-Driven**: Client detects changes and sends updates only when needed  
✅ **Flexible**: Easy switch between simulation and real device integration  
✅ **Lightweight**: <50Mi memory, <10m CPU overhead  
✅ **Read-Only ConfigMaps**: Configuration stored efficiently in ConfigMaps
