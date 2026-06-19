"""
Low-level MLflow metric logging primitives.

The high-level ``log_round_metrics`` now lives in ``logger.py`` and is the
canonical single call-site for all per-round metric logging.  This module
retains only:

  log_metrics            — thin wrapper around MlflowClient.log_metric
  set_version_metrics_tag / get_version_metrics_tag — model-registry tag helpers
"""

from .client import get_client


def log_metrics(run_id: str, metrics: dict, step: int) -> None:
    """Log a flat dict of metrics to an MLflow run at the given step."""
    client = get_client()
    for k, v in metrics.items():
        client.log_metric(run_id, k, float(v), step=step)


def set_version_metrics_tag(model_name: str, version: str, metrics: dict) -> None:
    """Set metrics as tags on a registered model version."""
    client = get_client()
    for k, v in metrics.items():
        client.set_model_version_tag(model_name, version, f"eval_{k}", str(v))


def get_version_metrics_tag(model_name: str, version: str) -> dict | None:
    """Get metrics from model version tags."""
    try:
        mv = get_client().get_model_version(model_name, version)
        metrics = {
            k[len("eval_"):]: float(v)
            for k, v in mv.tags.items()
            if k.startswith("eval_")
        }
        return metrics or None
    except Exception:
        return None
