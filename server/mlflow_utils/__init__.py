"""
MLflow utilities for federated learning — canonical logging package.

Modules
-------
client      : MLflow client singleton and run-ID management
schema      : CANONICAL_METRICS — single source of truth
logger      : log_round_metrics / log_aggregate_metrics with running accumulators
per_client  : Per-client data as JSON artifacts (not flat scalars)
run_summary : Summary HTML artifact for runs
metrics     : Low-level log_metrics primitive + model-version tag helpers
registry    : Model registry operations
model       : ONNX model I/O
workflow    : High-level aggregation workflow
"""

# ---------------------------------------------------------------------------
# Client / run management
# ---------------------------------------------------------------------------
from .client import (
    init_mlflow,
    get_client,
    get_run_id,
    get_champion_metrics,
    set_champion_metrics,
    setup_tracking,
    close_active_run,
    _run_id,
)

# ---------------------------------------------------------------------------
# Canonical schema
# ---------------------------------------------------------------------------
from .schema import CANONICAL_METRICS

# ---------------------------------------------------------------------------
# Canonical logging layer
# ---------------------------------------------------------------------------
from .logger import (
    log_round_metrics,
    log_aggregate_metrics,
    reset_run_accumulators,
)

# ---------------------------------------------------------------------------
# Artifact logging
# ---------------------------------------------------------------------------
from .per_client import log_per_client_artifact, reset_per_client_log
from .run_summary import log_run_summary_artifact, reset_run_summary_log

# ---------------------------------------------------------------------------
# Low-level helpers (kept for backward compatibility and workflow.py)
# ---------------------------------------------------------------------------
from .metrics import (
    log_metrics,
    set_version_metrics_tag,
    get_version_metrics_tag,
)

from .registry import (
    get_alias_version,
    set_alias,
    delete_alias,
    latest_registered_version,
    promote_if_better,
    cleanup_old_versions,
    cleanup_old_runs,
)

from .model import (
    log_weights_as_onnx,
    load_onnx_weights,
    load_onnx_model,
    save_model_to_mlflow,
)

from .workflow import aggregation_workflow

__all__ = [
    # Client
    "init_mlflow", "get_client", "get_run_id", "get_champion_metrics",
    "set_champion_metrics", "setup_tracking", "close_active_run", "_run_id",
    # Schema
    "CANONICAL_METRICS",
    # Canonical logging
    "log_round_metrics", "log_aggregate_metrics", "reset_run_accumulators",
    # Artifacts
    "log_per_client_artifact", "reset_per_client_log",
    "log_run_summary_artifact", "reset_run_summary_log",
    # Low-level / compat
    "log_metrics", "set_version_metrics_tag", "get_version_metrics_tag",
    "get_alias_version", "set_alias", "delete_alias", "latest_registered_version",
    "promote_if_better", "cleanup_old_versions", "cleanup_old_runs",
    "log_weights_as_onnx", "load_onnx_weights", "load_onnx_model", "save_model_to_mlflow",
    "aggregation_workflow",
]
