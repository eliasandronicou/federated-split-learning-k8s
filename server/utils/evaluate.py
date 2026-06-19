"""
Post-Training Evaluation Module for the Federated Learning Server
==================================================================

Problem
-------
Each federated round, clients report the accuracy of the *previous*
round's global model (pre-train accuracy).  In the last round the server
aggregates a new model but **never evaluates it** — there is no
subsequent round for clients to report back.

Solution — two evaluation modes
--------------------------------
1. **Client-reported** (primary, fair):
   Clients run ``client/{tinygrad,numpy}/evaluate.py`` which fetches the
   latest model, evaluates on their local test set (same data they used
   during training), and POST to ``/submit_evaluation``.  Once all
   clients report, the server computes the weighted accuracy and runs
   the ``evaluation_workflow`` (tag, promote, log — same pattern as
   ``aggregation_workflow`` but without gradient aggregation).

2. **Server-side ONNX** (optional, for foreign / held-out test data):
   ``python -m server.evaluate`` loads the latest ONNX model and
   evaluates it directly via onnxruntime on a dataset provided on the
   server.  Useful for comparing against a centralized test set.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from typing import List

import numpy as np

# Resolve imports regardless of working directory
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "shared"))

import mlflow_utils as mlflow
import protocol

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

NUM_CLIENTS     = int(os.getenv("NUM_CLIENTS", "1"))
MODEL_NAME      = os.getenv("MODEL_NAME", "federated_onnx_model")
EXPERIMENT_NAME = os.getenv("EXPERIMENT_NAME", "Federated_Learning_Benchmarks")
EVAL_BATCH_SIZE = int(os.getenv("EVAL_BATCH_SIZE", "512"))
PRE_EVAL_TIMEOUT_S = int(os.getenv("PRE_EVAL_TIMEOUT_S", "120"))  # max wait for straggler pre-eval reports

# ---------------------------------------------------------------------------
# Evaluation state (mirrors _agg_state in main.py)
# ---------------------------------------------------------------------------

_eval_state: dict = {
    "received":   [],       # list of (client_id, test_accuracy, num_test_samples)
    "client_ids": set(),
    "lock":       threading.Lock(),
}

# Per-round pre-eval completion events.
# _pre_eval_done[round_id] is set once all clients have reported (or timed out).
_pre_eval_done: dict[int, threading.Event] = {}
_pre_eval_done_lock = threading.Lock()


def get_or_create_pre_eval_event(round_id: int) -> threading.Event:
    """Return the completion event for ``round_id``, creating it if needed."""
    with _pre_eval_done_lock:
        if round_id not in _pre_eval_done:
            _pre_eval_done[round_id] = threading.Event()
        return _pre_eval_done[round_id]


def reset_eval_state() -> None:
    """Clear evaluation state for a fresh evaluation round."""
    with _eval_state["lock"]:
        _eval_state["received"] = []
        _eval_state["client_ids"] = set()


def _weighted_accuracy(entries: list[tuple[float, int]]) -> float | None:
    """Return sample-weighted mean accuracy, or None if no entries."""
    total = sum(n for _, n in entries)
    if total > 0:
        return sum(acc * n for acc, n in entries) / total
    if entries:
        return float(np.mean([acc for acc, _ in entries]))
    return None


# ---------------------------------------------------------------------------
# Pre-training client-reported evaluation (runs while clients train) Not USED!
# ---------------------------------------------------------------------------

def evaluate_with_client_reports(
    pre_train_reports: dict[str, tuple[float, int]],
    round_id: int,
    model_name: str = "federated_onnx_model",
) -> float | None:
    """Compute weighted accuracy from pre-training client reports and run
    ``evaluation_workflow`` to tag/promote the model.

    This is called once all clients (or the timeout) have sent their
    /report_pre_train_eval payloads — i.e. *while clients are still
    training locally*.  The function blocks only as long as needed for any
    remaining stragglers (up to ``PRE_EVAL_TIMEOUT_S``).

    Args:
        pre_train_reports: Snapshot of ``_pre_train_eval[round_id]`` at the
                           moment all clients have reported (or timed out).
        round_id:          Current federation round number.
        model_name:        Registered model name in MLflow.

    Returns:
        The weighted accuracy, or ``None`` if no valid reports were present.
    """
    if not pre_train_reports:
        print(f"  [ClientEval] round={round_id} — no pre-eval reports, skipping")
        return None

    entries = list(pre_train_reports.values())
    round_accuracy = _weighted_accuracy(entries)
    if round_accuracy is None:
        return None

    n_clients = len(entries)
    total_n = sum(n for _, n in entries)
    print(f"  [ClientEval] round={round_id} — "
          f"weighted accuracy={round_accuracy:.4f} over {n_clients} client(s) "
          f"({total_n} test samples)")

    evaluation_workflow(
        round_accuracy=round_accuracy,
        model_name=model_name,
        round_id=round_id,
    )
    return round_accuracy


# ---------------------------------------------------------------------------
# Client-reported evaluation workflow
# ---------------------------------------------------------------------------

def evaluation_workflow(
    *,
    round_accuracy: float,
    model_name: str = "federated_onnx_model",
    round_id: int,
) -> None:
    """Tag, promote, and log metrics for the latest model — no aggregation.

    Mirrors ``mlflow.aggregation_workflow`` steps 1-3 and 5 (skips
    step 4: no new model is registered since no gradients were applied).

    Args:
        round_accuracy: Weighted-average test accuracy across all clients.
        model_name:     Registered model name in MLflow.
        round_id:           Current federation round (used as MLflow step).
    """
    mlflow.setup_tracking()

    latest_v   = mlflow.get_alias_version(model_name, "latest_model")
    champion_v = mlflow.get_alias_version(model_name, "champion")
    champion_acc: float | None = None

    # --- Step 1: tag latest_model with the evaluation accuracy ---
    if latest_v is not None:
        mlflow.set_version_metrics_tag(
            model_name, latest_v, {"test_accuracy": round_accuracy},
        )
        print(f"  Eval — tagged latest_model v{latest_v} "
              f"with accuracy={round_accuracy:.4f}")

    # --- Step 2: load champion baseline ---
    if champion_v:
        if mlflow.get_champion_metrics() is not None:
            champion_acc = mlflow.get_champion_metrics()["test_accuracy"]
        else:
            stored = mlflow.get_version_metrics_tag(model_name, champion_v)
            if stored is not None:
                mlflow.set_champion_metrics(stored)
                champion_acc = stored["test_accuracy"]

    # --- Step 3: promote if better (or set first champion) ---
    if latest_v is not None:
        lm = {"test_accuracy": round_accuracy}
        if champion_acc is None:
            mlflow.set_alias(model_name, "champion", latest_v)
            mlflow.set_champion_metrics(lm)
            print(f"  No champion yet — v{latest_v} set as champion "
                  f"(accuracy={round_accuracy:.4f})")
        else:
            promoted = mlflow.promote_if_better(
                model_name, latest_v, round_accuracy, champion_acc,
            )
            if promoted:
                mlflow.set_champion_metrics(lm)

    # --- Step 4 (log metrics to MLflow run) ---
    run_id = mlflow._run_id
    if run_id:
        metrics_to_log: dict = {"latest_test_accuracy": round_accuracy}
        champ_metrics = mlflow.get_champion_metrics()
        if champ_metrics:
            metrics_to_log["champion_test_accuracy"] = champ_metrics["test_accuracy"]
        # Use a high step number so the eval point appears after all rounds
        mlflow.log_metrics(run_id, metrics_to_log, step=round_id)


# ---------------------------------------------------------------------------
# Server-side ONNX evaluation (optional — for foreign / held-out test data)
# ---------------------------------------------------------------------------

def evaluate_with_server_data(round_id: int = 10) -> tuple[float, float]:
    """Evaluate latest_model using onnxruntime on server-side test data.

    This is an **optional** mode for validating against a held-out /
    foreign test set that was never seen by any client.  For fair
    federated metrics, use the client-reported flow instead.
    """
    from utils import onnx_utils

    print("=" * 60)
    print("  Server-Side ONNX Evaluation (foreign test data)")
    print("=" * 60)

    uri = mlflow.setup_tracking()
    print(f"  MLflow URI : {uri}")
    print(f"  Model      : {MODEL_NAME}")

    latest_v = mlflow.get_alias_version(MODEL_NAME, "latest_model")
    if latest_v is None:
        print("  [ERROR] No latest_model alias found — nothing to evaluate.")
        sys.exit(1)

    onnx_model = mlflow.load_onnx_model(MODEL_NAME, "latest_model")
    if onnx_model is None:
        print("  [ERROR] Could not load ONNX model from registry.")
        sys.exit(1)

    # Rebuild ONNX graph from weights to ensure it has the correct input shape (e.g. for CIFAR-10)
    from utils.onnx_utils import onnx_to_weights, weights_to_onnx
    onnx_model = weights_to_onnx(onnx_to_weights(onnx_model))

    # Load test data from S3 (uploaded by dataset-prep Job)
    from dataset import load_server_test_set
    import mlflow as mlflow_base
    from mlflow.data import from_numpy

    test_x, test_y, dataset_name, source_url = load_server_test_set()
    print(f"  Test samples: {len(test_x)} (loaded from {source_url})")

    # Log the dataset to an MLflow run
    run_id = mlflow._run_id
    if run_id:
        try:
            mlflow_dataset = from_numpy(
                test_x, targets=test_y, source=source_url, name=f"{dataset_name}-test"
            )
            with mlflow_base.start_run(run_id=run_id):
                mlflow_base.log_input(mlflow_dataset, context="evaluation")
            print(f"  [MLflow] Logged dataset {dataset_name}-test")
        except Exception as e:
            print(f"  [MLflow] Failed to log dataset: {e}")

    t0 = time.perf_counter()
    results = onnx_utils.evaluate_onnx(
        onnx_model, test_x, test_y, batch_size=EVAL_BATCH_SIZE,
    )
    elapsed = time.perf_counter() - t0

    acc  = results["test_accuracy"]
    loss = results["test_loss"]
    cm   = results.get("confusion_matrix")
    print(f"  Test Accuracy : {acc:.4f}")
    print(f"  Test Loss     : {loss:.4f}")
    print(f"  Eval time     : {elapsed:.3f}s")

    if cm:
        from mlflow_utils.run_summary import log_confusion_matrix
        log_confusion_matrix(round_id, cm)

    evaluation_workflow(round_accuracy=acc, model_name=MODEL_NAME, round_id=round_id)

    # Log server accuracy and loss explicitly so they appear as distinct metrics
    run_id = mlflow._run_id
    if run_id:
        mlflow.log_metrics(
            run_id,
            {"server_accuracy": acc, "server_loss": loss},
            step=round_id,
        )
        print(f"  [MLflow] Logged server_accuracy={acc:.4f}  server_loss={loss:.4f}  (step={round_id})")

    print("=" * 60)
    print("  Evaluation complete")
    print("=" * 60)

    return acc, loss


if __name__ == "__main__":
    evaluate_with_server_data()
