"""
Training paradigm handlers for the FL client.
"""

import pickle
import numpy as np
from fastapi import Response

from config import CLIENT_ID, SERVER_FORWARD_URL
from status import get_current_status
from train_utils import evaluate_model
from train_federated import train_one_round
from train_split import train_one_round_split
from communication import upload_gradients, upload_data_for_server_training
from energy import _compute_energy_metrics, _compute_upload_energy


async def _handle_federated_learning(
    model, weights, round_id,
    is_training, is_evaluating,
    train_x, train_y, test_x, test_y,
    snapshot, mu_vals,
    round_start_time, status,
) -> Response:
    """Original FL path — full local training."""
    import time
    import time as sim_time

    # Load full weights into model
    model.set_weights(weights)
    print(f"  Loaded global weights (round {round_id})", flush=True)

    global_weights = weights

    # Pre-training evaluation
    pre_train_accuracy, pre_train_loss = 0.0, 0.0
    if is_evaluating:
        pre_train_accuracy, pre_train_loss = evaluate_model(model, test_x, test_y)
        print(f"  Pre-train accuracy: {pre_train_accuracy:.4f}", flush=True)

    # Local training
    metrics = {}
    gradients = []
    training_start_time = time.time()

    if is_training:
        client_mu = mu_vals.get(CLIENT_ID, 0.0)
        metrics = train_one_round(model, train_x, train_y, snapshot, round_id, mu_val=client_mu)
        trained_weights = model.get_weights()
        gradients = [
            (tw - rw).astype(np.float32)
            for tw, rw in zip(trained_weights, global_weights)
        ]
        training_end_time = time.time()

        # Add timing metrics for training clients
        metrics["training_time_s"] = round(training_end_time - training_start_time, 3)

        energy = _compute_energy_metrics(status, metrics["training_time_s"])
        metrics.update(energy)
    else:
        print("  Skipping local training (not selected)", flush=True)
        metrics = {
            "train_loss": 0.0,
            "train_accuracy": 0.0,
            "epochs_trained": 0,
            "num_samples": 0,
            "framework": "tinygrad",
            "client_id": CLIENT_ID,
            "training_time_s": 0.0,
            "energy_comp_j": 0.0,
        }

    # Add evaluation metrics
    metrics["pre_train_accuracy"] = pre_train_accuracy
    metrics["pre_train_loss"] = pre_train_loss
    metrics["num_test_samples"] = len(test_y) if is_evaluating else 0
    metrics["client_round_start_time"] = round_start_time

    # Apply Channel Capacity Constraint to Upload Time (only for training clients)
    if is_training:
        status = get_current_status()
        
        # In FL, the client uploads the full weights (~0.4 MB)
        up = _compute_upload_energy(status, model_size_mb=0.4)
        upload_delay_s = up["upload_delay_s"]

        print(f"  [Simulate] Upload Channel Capacity: {up['channel_capacity_mbps']:.2f} Mbps", flush=True)
        print(f"  [Simulate] Simulating {upload_delay_s:.2f}s upload delay...", flush=True)

        E_comp_j = metrics["energy_comp_j"]
        E_tx_j = up["E_tx_j"]
        E_total_j = E_comp_j + E_tx_j

        metrics["energy_tx_j"] = round(E_tx_j, 4)
        metrics["energy_total_j"] = round(E_total_j, 4)
        metrics["tx_power_dbm"] = round(up["tx_power_dbm"], 2)
        metrics["upload_time_s"] = round(upload_delay_s, 3)

        print(f"  [Energy] E_comp={E_comp_j:.4f}J, E_tx={E_tx_j:.4f}J, E_total={E_total_j:.4f}J", flush=True)
    else:
        # Non-selected clients report 0 energy and time
        metrics["energy_tx_j"] = 0.0
        metrics["energy_total_j"] = 0.0
        metrics["tx_power_dbm"] = 0.0
        metrics["upload_time_s"] = 0.0
        upload_delay_s = 0.0
        print(f"  [Energy] Not selected - E_comp=0.0J, E_tx=0.0J, E_total=0.0J", flush=True)

    sim_time.sleep(upload_delay_s)
    # Upload to server based on client selection
    if is_training:
        try:
            result = upload_gradients(
                gradients=gradients,
                num_train_samples=len(train_x),
                metrics=metrics,
                round_id=round_id,
            )
            print(f"  Upload {result.get('status', '?')}.", flush=True)
        except Exception as upload_err:
            print(f"  [ERROR] Upload failed: {upload_err}", flush=True)
    elif is_evaluating:
        try:
            from communication import submit_evaluation_results
            result = submit_evaluation_results(
                test_accuracy=pre_train_accuracy,
                num_test_samples=len(test_y),
                metrics=metrics,
            )
            print(f"  Evaluation upload → status={result.get('status', '?')}", flush=True)
        except Exception as eval_err:
            print(f"  [ERROR] Evaluation upload failed: {eval_err}", flush=True)

    return Response(
        content=pickle.dumps({
            "status": "ok", 
            "client_id": CLIENT_ID,
            "server_runtime": 0.0
        }),
        media_type="application/octet-stream",
    )


async def _handle_split_learning(
    model, weights, cut_layer_idx, round_id,
    is_training, is_evaluating,
    train_x, train_y, test_x, test_y,
    snapshot, mu_vals,
    round_start_time, status,
) -> Response:
    """Split-learning path: per-batch activation exchange with server.

    Client runs layers [0, cut_layer_idx), server runs the rest.
    After local epochs the client uploads its client-side weight deltas
    to the aggregation server (same ``/aggregate_weights`` endpoint).
    """
    import time
    import time as sim_time

    # Load only client-side weights
    client_layer_indices = list(range(cut_layer_idx))
    # The full weight list is [w0, b0, w1, b1, ...] — extract client portion
    client_weights = weights[: cut_layer_idx * 2]
    model.set_weights(client_weights, layer_indices=client_layer_indices)
    print(f"  Loaded client-side weights for layers {client_layer_indices} (round {round_id})", flush=True)

    # Pre-training evaluation is skipped in split mode since the client
    # doesn't have the full model.  The server should handle evaluation.
    pre_train_accuracy, pre_train_loss = 0.0, 0.0
    print(f"  [Split] Pre-train eval skipped (client has partial model)", flush=True)

    metrics = {}
    gradients = []
    training_start_time = time.time()

    if is_training:
        client_mu = mu_vals.get(CLIENT_ID, 0.0)
        metrics = train_one_round_split(
            model, train_x, train_y,
            cut_layer_idx=cut_layer_idx,
            server_forward_url=SERVER_FORWARD_URL,
            global_snapshot=snapshot,
            round_id=round_id,
            mu_val=client_mu,
        )
        training_end_time = time.time()
        total_time = training_end_time - training_start_time
        server_time = metrics.get("server_runtime", 0.0)
        metrics["training_time_s"] = round(max(0.0, total_time - server_time), 3)

        # Client-side weight deltas only
        trained_client_weights = model.get_weights(layer_indices=client_layer_indices)
        gradients = [
            (tw - rw).astype(np.float32)
            for tw, rw in zip(trained_client_weights, client_weights)
        ]
        
        energy = _compute_energy_metrics(status, metrics["training_time_s"])
        metrics.update(energy)
    else:
        print("  Skipping split training (not selected)", flush=True)
        metrics = {
            "train_loss": 0.0, "train_accuracy": 0.0,
            "epochs_trained": 0, "num_samples": 0,
            "framework": "tinygrad", "client_id": CLIENT_ID,
            "training_time_s": 0.0, "energy_comp_j": 0.0,
            "split_mode": True, "cut_layer_idx": cut_layer_idx,
        }

    metrics["pre_train_accuracy"] = pre_train_accuracy
    metrics["pre_train_loss"] = pre_train_loss
    metrics["num_test_samples"] = 0  # eval handled server-side in split mode
    metrics["client_round_start_time"] = round_start_time
    metrics["cut_layer"] = cut_layer_idx / model.num_layers
    metrics["cut_layer_idx"] = cut_layer_idx

    # Upload simulation + energy
    if is_training:
        # In Split Learning, we upload the cut layer weights + intermediate activations
        fraction = cut_layer_idx / model.num_layers
        weights_mb = 0.4 * fraction
        activations_mb = metrics.get("activation_bytes_sent", 0) / (1024 * 1024)
        total_upload_mb = weights_mb + activations_mb

        up = _compute_upload_energy(get_current_status(), model_size_mb=total_upload_mb)
        upload_delay_s = up["upload_delay_s"]

        print(f"  [Simulate] Upload Channel Capacity: {up['channel_capacity_mbps']:.2f} Mbps", flush=True)
        print(f"  [Simulate] Simulating {upload_delay_s:.2f}s upload delay...", flush=True)

        E_comp_j = metrics["energy_comp_j"]
        E_total_j = E_comp_j + up["E_tx_j"]
        metrics["energy_tx_j"] = up["E_tx_j"]
        metrics["energy_total_j"] = round(E_total_j, 4)
        metrics["tx_power_dbm"] = up["tx_power_dbm"]
        metrics["upload_time_s"] = round(upload_delay_s, 3)
        print(f"  [Energy] E_comp={E_comp_j:.4f}J, E_tx={up['E_tx_j']:.4f}J, E_total={E_total_j:.4f}J", flush=True)

        sim_time.sleep(upload_delay_s)

        try:
            result = upload_gradients(
                gradients=gradients,
                num_train_samples=len(train_x),
                metrics=metrics,
                round_id=round_id,
            )
            print(f"  Upload {result.get('status', '?')}.", flush=True)
        except Exception as upload_err:
            print(f"  [ERROR] Upload failed: {upload_err}", flush=True)
    else:
        metrics["energy_tx_j"] = 0.0
        metrics["energy_total_j"] = 0.0
        metrics["tx_power_dbm"] = 0.0
        metrics["upload_time_s"] = 0.0

    return Response(
        content=pickle.dumps({
            "status": "ok", 
            "client_id": CLIENT_ID, 
            "mode": "split",
            "server_runtime": metrics.get("server_runtime", 0.0)
        }),
        media_type="application/octet-stream",
    )


async def _handle_server_only(
    model, weights, round_id, is_training,
    train_x, train_y, test_x, test_y,
    round_start_time, status,
) -> Response:
    """Server-only training (benchmark mode, cut_layer=0.0).

    The client uploads its raw features + labels so the server can train
    the full model centrally.  No local training or evaluation is performed.
    """
    print(f"  [ServerOnly] Uploading raw data to server for centralised training", flush=True)

    if is_training:
        result = upload_data_for_server_training(
            features=train_x,
            labels=train_y,
            round_id=round_id,
        )
        if result:
            print(f"  [ServerOnly] Data upload → status={result.get('status', '?')}", flush=True)
        else:
            print(f"  [ServerOnly] Data upload failed", flush=True)

    metrics = {
        "train_loss": 0.0, "train_accuracy": 0.0,
        "epochs_trained": 0, "num_samples": len(train_x),
        "framework": "tinygrad", "client_id": CLIENT_ID,
        "training_time_s": 0.0,
        "energy_comp_j": 0.0, "energy_tx_j": 0.0,
        "energy_total_j": 0.0, "tx_power_dbm": 0.0,
        "upload_time_s": 0.0,
        "pre_train_accuracy": 0.0, "pre_train_loss": 0.0,
        "num_test_samples": 0,
        "client_round_start_time": round_start_time,
        "server_only_mode": True,
    }

    return Response(
        content=pickle.dumps({
            "status": "ok", 
            "client_id": CLIENT_ID, 
            "mode": "server_only",
            "server_runtime": 0.0
        }),
        media_type="application/octet-stream",
    )
