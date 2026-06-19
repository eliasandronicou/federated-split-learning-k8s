# MLflow Package - Modular Structure

This package provides organized MLflow functionality for the federated learning server.

## 📁 Package Structure

```
mlflow_utils/
├── __init__.py       # Package exports and backward compatibility
├── client.py         # MLflow client and tracking setup
├── schema.py         # Canonical metric schema definitions
├── logger.py         # High-level round/aggregate metric logging
├── per_client.py     # HTML artifact logging for per-client data
├── run_summary.py    # HTML artifact logging for run-level summaries
├── metrics.py        # Low-level metrics logging utilities
├── registry.py       # Model registry operations
├── model.py          # ONNX model I/O operations
└── workflow.py       # High-level aggregation workflows
```

## 📦 Modules

### `client.py` - MLflow Client & Tracking

**Purpose:** MLflow client initialization and tracking setup

**Functions:**
- `get_client()` - Get or create MLflow tracking client
- `get_run_id()` - Get current run ID
- `get_champion_metrics()` / `set_champion_metrics()` - Champion metrics cache
- `setup_tracking()` - Setup MLflow tracking URI
- `init_mlflow()` - Initialize MLflow and start a new run
- `close_active_run()` - Close active MLflow run

---

### `schema.py` - Canonical Metrics Definitions

**Purpose:** The single source of truth for all metric names.

**Variables:**
- `CANONICAL_METRICS` - Dictionary of metric names and their types (e.g., `per_round`, `aggregate`).

---

### `logger.py` - Canonical Logging Layer

**Purpose:** Assembles and logs MLflow metrics per round, with accumulators so there's no need to fetch MLflow history.

**Functions:**
- `log_round_metrics(round_id, ...)` - Log per-round federated learning metrics.
- `log_aggregate_metrics(round_id)` - Flush "aggregate" cadence metrics (e.g., total accuracy across rounds).
- `reset_run_accumulators()` - Zero out accumulated sums when starting a new MLflow run.

---

### `per_client.py` & `run_summary.py` - HTML Artifact Logging

**Purpose:** Provides logic to generate MLflow HTML artifacts that are updated each round.
- `per_client.py`: Logs per-client details (selected status, gradient acceptance, actual vs predicted time) inside an HTML summary.
- `run_summary.py`: Builds a full history of metrics including sparklines and confusion matrices into `run_summary.html`.

---

### `metrics.py` - Low-Level Metrics Logging

**Purpose:** Log simple metrics to MLflow runs, mainly kept as a thin wrapper.

**Functions:**
- `log_metrics(run_id, metrics, step)` - Log metrics to a specific run.
- `set_version_metrics_tag(model_name, version, metrics)` - Tag model version with metrics.
- `get_version_metrics_tag(model_name, version)` - Get metrics from model version tags.

---

### `registry.py` - Model Registry

**Purpose:** Model registry operations (aliases, promotion, cleanup).

**Functions:**
- `get_alias_version(model_name, alias)` - Get model version by alias
- `set_alias(model_name, alias, version)` - Set alias for a model version
- `delete_alias(model_name, alias)` - Delete an alias
- `latest_registered_version(model_name)` - Get latest registered version
- `promote_if_better(model_name, latest_v, latest_acc, champion_acc)` - Promote model if better
- `cleanup_old_versions(model_name, keep)` - Delete old un-aliased versions
- `cleanup_old_runs(model_name, keep)` - Delete old terminated runs

---

### `model.py` - ONNX Model I/O

**Purpose:** Load and save ONNX models to/from MLflow

**Functions:**
- `log_weights_as_onnx(weights, run_id, model_name, ...)` - Convert weights → ONNX → log to MLflow
- `load_onnx_weights(model_name, alias)` - Load weights from registered ONNX model
- `load_onnx_model(model_name, alias)` - Load ONNX ModelProto by alias
- `save_model_to_mlflow(weights, version_alias, model_name)` - High-level save function

---

### `workflow.py` - High-Level Workflows

**Purpose:** Complete federated learning workflows

**Functions:**
- `aggregation_workflow(aggregated_weights, round_accuracy, round_id, ...)` - Full aggregation workflow
  - Tag current model with accuracy
  - Load champion baseline
  - Promote if better
  - Register new aggregated model
  - Log metrics
  - Log energy consumption
  - Cleanup old versions/runs

---

## ✅ Benefits

1. **Modularity** - Each file has a single, focused responsibility
2. **Readability** - Smaller files (~80-160 lines each)
3. **Maintainability** - Easy to locate and modify specific functionality
4. **Organization** - Related functions grouped logically
