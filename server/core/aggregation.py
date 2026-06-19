"""
Gradient aggregation logic for federated learning.

Slim orchestrator: pure gradient aggregation + round workflow.
Profile updates, metrics computation, latency bias, and MLflow logging
are delegated to their respective modules.
"""

import time
import numpy as np
from concurrent.futures import ThreadPoolExecutor

import state
import mlflow_utils as mlflow

from utils.metrics import compute_round_metrics, compute_client_energy_timestamps
from utils.profiles import update_client_profiles
from selection.latency import update_latency_bias
from utils.round_logging import log_round


# Thread pool for running aggregation in background
_executor = ThreadPoolExecutor(max_workers=1)


def aggregate_gradients(
    gradients_list: list[tuple[str, list[np.ndarray], int, dict]],
    current_weights: list[np.ndarray],
) -> list[np.ndarray]:
    """
    Aggregate gradients from multiple clients.
    
    Args:
        gradients_list: List of (client_id, gradients, num_samples, metrics)
        current_weights: Current global weights
    
    Returns:
        Updated global weights
    """
    if not gradients_list:
        return current_weights
    
    total_samples = sum(n for _, _, n, _ in gradients_list)
    
    if total_samples == 0:
        print("  [WARN] No training samples - keeping current weights")
        return current_weights
    
    # Weighted average of gradients
    num_layers = len(current_weights)
    aggregated_delta = [np.zeros_like(w) for w in current_weights]
    
    # Count how many clients sent gradients for each layer
    layer_counts = [0] * num_layers
    for _, grads, _, _ in gradients_list:
        for i in range(min(num_layers, len(grads))):
            layer_counts[i] += 1
            
    for client_id, grads, n_samples, _ in gradients_list:
        # Avoid double-weighting: clients with more data already produce proportionally larger updates 
        # (since they run for fixed epochs, they take more steps).
        # We use uniform weighting to average the client-drift vectors for each layer.
        for i in range(min(num_layers, len(grads))):
            weight = 1.0 / layer_counts[i] if layer_counts[i] > 0 else 0.0
            aggregated_delta[i] += weight * grads[i]
            
    # Compute per-client divergence for adaptive FedProx
    for client_id, grads, n_samples, metrics in gradients_list:
        div = 0.0
        for i in range(min(num_layers, len(grads))):
            div += np.linalg.norm(grads[i] - aggregated_delta[i]) ** 2
        metrics["divergence"] = float(np.sqrt(div))
    
    from config import AGGREGATION_STRATEGY, FEDADAM_BETA1, FEDADAM_BETA2, FEDADAM_EPS, SERVER_LR, ALLOW_PERSISTENT_STATE, FEDADAM_MOMENTUM_BUFFER_SIZE
    
    if AGGREGATION_STRATEGY.lower() == "fedadam":
        # Get round counter (t) for bias correction.
        # Ensure t > 0 to avoid division by zero. Use current_round from state.
        t = max(1, state.get_agg_state().get("round", 1))
        
        # We need m and v
        if ALLOW_PERSISTENT_STATE:
            m, v = state.get_fedadam_state()
            if not m:
                m = [np.zeros_like(w) for w in current_weights]
                v = [np.zeros_like(w) for w in current_weights]
            
            new_m = []
            new_v = []
            for i in range(num_layers):
                if layer_counts[i] > 0:
                    m_i = FEDADAM_BETA1 * m[i] + (1 - FEDADAM_BETA1) * aggregated_delta[i]
                    v_i = FEDADAM_BETA2 * v[i] + (1 - FEDADAM_BETA2) * (aggregated_delta[i] ** 2)
                else:
                    m_i = m[i]
                    v_i = v[i]
                new_m.append(m_i)
                new_v.append(v_i)
            
            state.set_fedadam_state(new_m, new_v)
            m_hat = [m_i / (1 - FEDADAM_BETA1 ** t) for m_i in new_m]
            v_hat = [v_i / (1 - FEDADAM_BETA2 ** t) for v_i in new_v]
            
        else:
            # Stateless approximation
            state.update_delta_buffer(aggregated_delta, FEDADAM_MOMENTUM_BUFFER_SIZE)
            buffer = state.get_delta_buffer()
            
            # Compute EMA over the buffer for m
            m_hat = [np.zeros_like(w) for w in current_weights]
            weight_sum = 0.0
            
            for k, delta_k in enumerate(buffer):
                # most recent delta has weight 1, previous beta1, previous beta1^2 etc.
                # buffer is ordered from oldest to newest
                age = len(buffer) - 1 - k
                w_k = FEDADAM_BETA1 ** age
                for i in range(num_layers):
                    m_hat[i] += w_k * delta_k[i]
                weight_sum += w_k
                
            m_hat = [m_i / weight_sum if weight_sum > 0 else np.zeros_like(m_i) for m_i in m_hat]
            
            # v_hat approximated as current delta squared or m_hat squared
            v_hat = [delta ** 2 for delta in aggregated_delta]

        new_weights = [
            (w + SERVER_LR * m_h / (np.sqrt(v_h) + FEDADAM_EPS)).astype(np.float32) if layer_counts[i] > 0 else w.astype(np.float32)
            for i, (w, m_h, v_h) in enumerate(zip(current_weights, m_hat, v_hat))
        ]
    else:
        # Standard FedAvg / Default
        new_weights = [
            (w + delta).astype(np.float32) if layer_counts[i] > 0 else w.astype(np.float32)
            for i, (w, delta) in enumerate(zip(current_weights, aggregated_delta))
        ]
    
    return new_weights


def run_aggregation() -> int:
    """
    Run the aggregation workflow.
    
    This function:
    1. Aggregates gradients from received clients
    2. Updates global weights
    3. Computes metrics and logs them
    4. Updates client profiles and latency bias
    5. Advances round counter
    
    Returns:
        Current round number after aggregation
    """
    agg_state = state.get_agg_state()
    current_round = agg_state["round"]
    received = agg_state["received"]
    round_start_time = agg_state.get("round_start_time", 0.0)

    # Capture wall-clock elapsed time
    import time as _time
    _wall_end = _time.time()
    T_round_wall = (_wall_end - round_start_time) if round_start_time > 0 else None
    
    print(f"\n=== Aggregation for Round {current_round} ===")
    print(f"  Received gradients from {len(received)} clients")
    
    # --- Step 1: Aggregate gradients ---
    current_weights = state.get_global_weights()
    agg_start_time = _time.time()
    new_weights = aggregate_gradients(received, current_weights)
    agg_end_time = _time.time()
    aggregation_time_s = agg_end_time - agg_start_time
    state.set_global_weights(new_weights)
    
    # --- Step 2: Compute round metrics ---
    metrics = compute_round_metrics(received, aggregation_time_s)
    
    # Compute round accuracy from client pre-train accuracy reports
    from utils import evaluate
    acc_entries = [
        (m.get("pre_train_accuracy", 0.0), m.get("num_test_samples", 0))
        for _, _, _, m in received
        if m.get("num_test_samples", 0) > 0
    ]
    round_accuracy = evaluate._weighted_accuracy(acc_entries)
    
    # --- Step 3: MLflow aggregation workflow ---
    client_energy_timestamps = compute_client_energy_timestamps(received, round_start_time)
    
    from config import MODEL_NAME
    try:
        mlflow.aggregation_workflow(
            aggregated_weights=new_weights,
            round_accuracy=round_accuracy,
            round_id=current_round,
            round_metrics=metrics,
            model_name=MODEL_NAME,
            client_energy_timestamps=client_energy_timestamps,
        )
    except Exception as e:
        print(f"  [WARN] Failed to run MLflow aggregation workflow: {e}")
        import traceback
        traceback.print_exc()
        
    # --- Step 4: Update global EMAs ---
    n_rec = max(len(received), 1)
    round_mean_loss = metrics.get("total_loss", 0.0) / n_rec
    l_global_mean_ema = agg_state.get("l_global_mean_ema", max(0.5, round_mean_loss))
    l_global_mean_ema = 0.9 * l_global_mean_ema + 0.1 * round_mean_loss
    
    divergences = [m.get("divergence") for _, _, _, m in received if "divergence" in m]
    if divergences:
        round_mean_div = float(np.mean(divergences))
        div_ref = agg_state.get("divergence_ref_global", round_mean_div)
        div_ref = 0.7 * div_ref + 0.3 * round_mean_div
    else:
        div_ref = agg_state.get("divergence_ref_global", 0.0)
        
    state.update_agg_state({
        "l_global_mean_ema": l_global_mean_ema,
        "divergence_ref_global": div_ref,
    })
    
    # --- Step 5: Update client profiles ---
    from utils.profiles import _inject_gradient_norms
    _inject_gradient_norms(received)
    update_client_profiles(received, metrics)

    # --- Step 6: Update latency bias ---
    n_missed, K_actual = update_latency_bias(received, round_start_time)

    # --- Step 7: Log round metrics to MLflow ---
    metrics["n_stragglers"] = n_missed
    metrics["K_actual"]     = K_actual
    try:
        log_round(
            current_round, received, round_accuracy, metrics,
            T_round_wall, n_missed, K_actual,
        )
    except Exception as e:
        print(f"  [WARN] Failed to log round metrics: {e}")
        import traceback; traceback.print_exc()

    # --- Step 8: Advance round ---
    next_round = current_round + 1
    state.update_agg_state({
        "received": [],
        "client_ids": set(),
        "round": next_round,
        "round_start_time": time.time(),
    })
    state.clear_client_timestamps()
    
    return current_round
