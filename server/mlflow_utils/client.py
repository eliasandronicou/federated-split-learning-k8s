"""
MLflow client and tracking setup.
"""

import os
import mlflow
import mlflow.tracking

# ---------------------------------------------------------------------------
# Shared state
# ---------------------------------------------------------------------------

_run_id: str | None = None
_client: mlflow.tracking.MlflowClient | None = None
_champion_metrics: dict | None = None


def get_client() -> mlflow.tracking.MlflowClient:
    """Get or create MLflow tracking client."""
    global _client
    if _client is None:
        _client = mlflow.tracking.MlflowClient()
    return _client


def get_run_id() -> str | None:
    """Get the current MLflow run ID."""
    return _run_id


def get_champion_metrics() -> dict | None:
    """Get cached champion metrics."""
    return _champion_metrics


def set_champion_metrics(metrics: dict) -> None:
    """Set cached champion metrics."""
    global _champion_metrics
    _champion_metrics = metrics


def setup_tracking() -> str:
    """Setup MLflow tracking URI."""
    uri = os.getenv(
        "MLFLOW_TRACKING_URI",
        "http://mlflow.mlflow.svc.cluster.local:5000",
    )
    mlflow.set_tracking_uri(uri)
    return uri


def init_mlflow() -> None:
    """Initialize MLflow tracking and start a new run."""
    global _run_id
    
    from config import MLFLOW_TRACKING_URI, MLFLOW_EXPERIMENT_NAME, NUM_CLIENTS, AGGREGATION_STRATEGY, TRAINING_SELECTION_STRATEGY, DATASET
    
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)
    run_name = (
        f"FL_{AGGREGATION_STRATEGY}_{NUM_CLIENTS}Clients_{TRAINING_SELECTION_STRATEGY}_{DATASET}"
    )
    # Close any existing run
    close_active_run()
    
    # Start new run
    mlflow.start_run(run_name=run_name)
    mlflow.set_tag("Dataset", DATASET)
    _run_id = mlflow.active_run().info.run_id
    print(f"  [MLflow] Started run {_run_id[:8]}...")

    # Log the server test dataset to the run
    try:
        from dataset import load_server_test_set
        from mlflow.data import from_numpy
        
        test_x, test_y, dataset_name, source_url = load_server_test_set()
        
        try:
            import state
            state._server_test_data = (test_x, test_y)
        except Exception as st_e:
            pass
            
        mlflow_dataset = from_numpy(
            test_x, targets=test_y, source=source_url, name=f"{dataset_name}-test"
        )
        mlflow.log_input(mlflow_dataset, context="training")
        print(f"  [MLflow] Logged dataset {dataset_name}-test to run")
    except Exception as e:
        print(f"  [MLflow] Failed to log dataset: {e}")


def close_active_run() -> None:
    """Close the active MLflow run if one exists."""
    if mlflow.active_run():
        print("Ending MLflow run...")
        mlflow.end_run()
        print("MLflow run ended")
