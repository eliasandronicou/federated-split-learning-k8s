"""
High-level MLflow workflows for federated learning.
"""

import traceback
import numpy as np
from typing import List

from .client import get_run_id, get_champion_metrics, set_champion_metrics, setup_tracking
from .metrics import log_metrics, set_version_metrics_tag, get_version_metrics_tag
from .registry import (
    get_alias_version,
    set_alias,
    promote_if_better,
    cleanup_old_versions,
    cleanup_old_runs,
)
from .model import log_weights_as_onnx


def aggregation_workflow(
    *,
    aggregated_weights: List[np.ndarray],
    round_accuracy: float | None,
    round_id: int,
    round_metrics: dict | None = None,
    model_name: str = "federated_onnx_model",
    client_energy_timestamps: dict[str, tuple[float, float]] | None = None,
) -> str | None:
    """Register (ONNX) and possibly promote the aggregated model.

    Accuracy is provided by the clients: each client evaluates the **received**
    global model on its local test set *before* training, then reports
    ``pre_train_accuracy`` + ``num_test_samples``.  The server computes a
    weighted average (``round_accuracy``) and uses it for champion promotion.
    No raw test data is ever sent to the server.

    Args:
        aggregated_weights: New global weight list (protocol layout) after
                            applying the averaged gradients.
        round_accuracy:     Weighted-average pre-training test accuracy across
                            all clients for this round.  ``None`` when no
                            client reported test samples.
        round_id:           Current federation round (used as MLflow step).
        model_name:         Registered model name in MLflow.
        client_energy_timestamps: Per-client energy window timestamps
                            ``{client_id: (start_ts, end_ts), …}``

    Returns:
        The MLflow run_id for metric-logging continuity.
    """
    setup_tracking()

    run_id = get_run_id()

    # --- Log energy unit as a run param once (round 1) for documentation ---
    # All four energy layers (E_train, E_comm, E_query, E_radio) are in joules.
    # Note: large E_train / E_comm ratios are expected because simulated training
    # FLOPs dominate over the low-bandwidth wireless link model (1 MHz channel).
    if run_id and round_id == 1:
        try:
            import mlflow as _mlflow_sdk
            _mlflow_sdk.log_param("energy_unit", "joules")
        except Exception:
            pass  # non-fatal; param is informational
    # -------------------------------------------------------------------------

    champion_metrics = get_champion_metrics()

    # Resolve the version currently sitting under the latest_model alias.
    # This is the model that was sent to clients this round — their
    # pre_train_accuracy is the accuracy of THIS version.
    current_latest_v = get_alias_version(model_name, "latest_model")
    champion_v = get_alias_version(model_name, "champion")
    champion_acc: float | None = None

    # --- Step 1: tag the current latest_model with the clients' accuracy ---
    # round_accuracy is the weighted-average accuracy of the model the clients
    # received (latest_model) evaluated on their local test sets before training.
    if round_accuracy is not None and current_latest_v is not None:
        lm = {"test_accuracy": round_accuracy}
        set_version_metrics_tag(model_name, current_latest_v, lm)
        print(f"  Round {round_id} — tagged latest_model v{current_latest_v} "
              f"with client accuracy={round_accuracy:.4f}")

    # --- Step 2: load champion baseline (cached or from tag) ---
    if champion_v:
        if champion_metrics is not None:
            champion_acc = champion_metrics["test_accuracy"]
            print(f"  Champion baseline (cached): {champion_acc:.4f}")
        else:
            stored = get_version_metrics_tag(model_name, champion_v)
            if stored is not None:
                set_champion_metrics(stored)
                champion_acc = stored["test_accuracy"]
                print(f"  Champion baseline (from tag): {champion_acc:.4f}")

    # --- Step 3: compare latest_model vs champion and promote if better ---
    # (or set as champion for the first time if none exists)
    if round_accuracy is not None and current_latest_v is not None:
        lm = {"test_accuracy": round_accuracy}
        if champion_acc is None:
            # No champion yet — latest_model becomes champion
            set_alias(model_name, "champion", current_latest_v)
            set_champion_metrics(lm)
            print(f"  No champion yet — v{current_latest_v} set as champion "
                  f"(accuracy={round_accuracy:.4f})")
        else:
            promoted = promote_if_better(
                model_name, current_latest_v, round_accuracy, champion_acc
            )
            if promoted:
                # promote_if_better already moved the alias; update the cache
                set_champion_metrics(lm)
    else:
        if champion_acc is None and current_latest_v is not None:
            # No accuracy data and no champion — set latest_model as champion
            # without tagging (no accuracy to store yet)
            set_alias(model_name, "champion", current_latest_v)
            print(f"  No accuracy reported and no champion — "
                  f"v{current_latest_v} set as initial champion")

    # --- Step 4: register the newly aggregated model as the new latest_model ---
    new_latest_v = log_weights_as_onnx(
        aggregated_weights,
        run_id,
        model_name,
        artifact_path="onnx_model",
    )
    set_alias(model_name, "latest_model", new_latest_v)
    print(f"  New aggregated model registered as latest_model v{new_latest_v}")

    # --- Step 5: log metrics to MLflow run ---
    if run_id:
        metrics_to_log: dict = {}
        if round_accuracy is not None:
            metrics_to_log["latest_test_accuracy"] = round_accuracy
        current_champion_metrics = get_champion_metrics()
        if current_champion_metrics:
            metrics_to_log["champion_test_accuracy"] = current_champion_metrics["test_accuracy"]
        if metrics_to_log:
            log_metrics(run_id, metrics_to_log, step=round_id)

    # --- Step 5b: compute and log confusion matrix to run summary ---
    try:
        import state
        if hasattr(state, '_server_test_data'):
            test_x, test_y = state._server_test_data
            from server.onnx_utils import weights_to_onnx, evaluate_onnx
            from .run_summary import log_confusion_matrix
            
            onnx_model = weights_to_onnx(aggregated_weights)
            results = evaluate_onnx(onnx_model, test_x, test_y)
            if "confusion_matrix" in results:
                log_confusion_matrix(round_id, results["confusion_matrix"])
    except Exception as cm_e:
        print(f"  [CM] Failed to compute confusion matrix: {cm_e}")

    # --- Step 6: store energy consumption data ---
    # Energy metrics are now collected during aggregation (from client simulations)
    # and logged via log_round_metrics. We just store them for /energy endpoint access.
    if round_metrics:
        try:
            try:
                from server.energy import store_round_energy
            except ImportError:
                from utils.energy import store_round_energy
            
            # Extract energy data from round_metrics dictionary
            energy_data = {
                "total_energy_j": round_metrics.get("total_power_j", 0.0),
                "total_energy_comp_j": round_metrics.get("total_energy_comp_j", 0.0),
                "total_energy_tx_j": round_metrics.get("total_energy_tx_j", 0.0),
                "client_energy_j": round_metrics.get("client_powers_j", {}),
                "client_energy_comp_j": round_metrics.get("client_energy_comp_j", {}),
                "client_energy_tx_j": round_metrics.get("client_energy_tx_j", {}),
            }
            store_round_energy(round_id, energy_data)
        except Exception as e:
            print(f"  [Energy] Could not store energy for round {round_id}: {e}")
            traceback.print_exc()

    cleanup_old_versions(model_name, keep=25)
    cleanup_old_runs(model_name, keep=25)
    return run_id
