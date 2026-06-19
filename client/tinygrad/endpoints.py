"""
FastAPI endpoint handlers for the FL client.

Supports three training paradigms controlled by ``cut_layer``:
  1.0  — Traditional Federated Learning (full local training)
  0–1  — Split Learning  (per-batch activation exchange with server)
  0.0  — Server-only training (benchmark: client uploads raw data)
"""

import pickle
import traceback
from fastapi import Request, Response

from config import CLIENT_ID, CUT_LAYER
import client_state
from status import get_current_status, check_status_change, should_reject_training, send_status
from handlers import _handle_federated_learning, _handle_split_learning, _handle_server_only


# ───────────────────────────────────────────────────────────────────────────
# Helpers
# ───────────────────────────────────────────────────────────────────────────

def _resolve_cut_layer(data: dict) -> float:
    """Determine effective cut_layer for this round.

    Priority: server payload → env-var default.
    When the env-var is set to 0.5 (adaptive mode), the server is expected
    to send the actual value per round.
    """
    server_cut = data.get("cut_layer")
    if server_cut is not None:
        return float(server_cut)
    return CUT_LAYER


# ───────────────────────────────────────────────────────────────────────────
# Main endpoint
# ───────────────────────────────────────────────────────────────────────────

async def receive_model_handler(request: Request) -> Response:
    """
    Receive model pushed from the aggregation server and immediately train.
    
    Payload (pickled dict):
      - weights: list[np.ndarray]
      - round_id: int
      - training_clients: list[str]
      - eval_clients: list[str]
      - cut_layer: float  (optional, for adaptive SplitFed)
    """
    try:
        import time
        round_start_time = time.time()
        
        payload = await request.body()
        data = pickle.loads(payload)  # noqa: S301
        
        round_id = data.get("round_id", 0)
        weights = data["weights"]
        training_clients = data.get("training_clients", [])
        eval_clients = data.get("eval_clients", [])
        mu_vals = data.get("mu_vals", {})

        # ── Resolve training paradigm ────────────────────────────────────
        cut_layer = _resolve_cut_layer(data)
        model = client_state.get_model()

        import protocol
        cut_layer_idx = protocol.compute_cut_index(cut_layer, model.num_layers)

        mode_label = {
            model.num_layers: "FL",
            0: "ServerOnly",
        }.get(cut_layer_idx, f"Split@{cut_layer_idx}")
        
        print(f"\n--- Round {round_id}  [{mode_label}] ---", flush=True)
        print(f"  [Push] Received model from server  cut_layer={cut_layer}", flush=True)

        # ── Download delay simulation ────────────────────────────────────
        import time as sim_time
        
        status = get_current_status()
        wireless_status = status.get("wireless", {})
        channel_capacity_mbps = wireless_status.get("channel_capacity_mbps", 20.0)
        
        # Model is roughly ~4 MB
        model_size_mb = 4 
        download_delay_s = model_size_mb / max(0.001, channel_capacity_mbps)
        
        print(f"  [Simulate] Download Channel Capacity: {channel_capacity_mbps:.2f} Mbps", flush=True)
        print(f"  [Simulate] Simulating {download_delay_s:.2f}s download delay...", flush=True)
        sim_time.sleep(download_delay_s)
        print(f"  [Simulate] Download complete.", flush=True)
        
        # Check for status changes and send update if needed
        curr_status = get_current_status()
        prev_status = client_state.get_prev_status()
        if check_status_change(prev_status, curr_status):
            send_status(is_startup=False)
            client_state.update_prev_status(curr_status)
        
        # Check if client should reject training
        should_reject, reject_reason = should_reject_training()
        if should_reject:
            print(f"  [Reject] {reject_reason} — skipping this round", flush=True)
            return Response(
                content=pickle.dumps({"status": "rejected", "reason": reject_reason, "client_id": CLIENT_ID}),
                media_type="application/octet-stream",
            )
        
        # Determine if this client should train/evaluate
        is_training = CLIENT_ID in training_clients if training_clients else True
        is_evaluating = CLIENT_ID in eval_clients if eval_clients else True
        
        if not is_training and not is_evaluating:
            print(f"  [Excluded] Not selected for training or evaluation", flush=True)
        
        train_x, train_y, test_x, test_y = client_state.get_train_data()
        global_weights = weights
        snapshot = [w.copy() for w in global_weights]

        # ─────────────────────────────────────────────────────────────────
        # BRANCH 1: Server-only training (cut_layer == 0.0)
        # ─────────────────────────────────────────────────────────────────
        if cut_layer_idx == 0:
            return await _handle_server_only(
                model, weights, round_id, is_training,
                train_x, train_y, test_x, test_y,
                round_start_time, status,
            )

        # ─────────────────────────────────────────────────────────────────
        # BRANCH 2: Split Learning (0 < cut_layer_idx < num_layers)
        # ─────────────────────────────────────────────────────────────────
        if cut_layer_idx < model.num_layers:
            return await _handle_split_learning(
                model, weights, cut_layer_idx, round_id,
                is_training, is_evaluating,
                train_x, train_y, test_x, test_y,
                snapshot, mu_vals,
                round_start_time, status,
            )

        # ─────────────────────────────────────────────────────────────────
        # BRANCH 3: Traditional Federated Learning (cut_layer_idx == N)
        # ─────────────────────────────────────────────────────────────────
        return await _handle_federated_learning(
            model, weights, round_id,
            is_training, is_evaluating,
            train_x, train_y, test_x, test_y,
            snapshot, mu_vals,
            round_start_time, status,
        )
        
    except Exception as e:
        print(f"  [ERROR] Failed to process model: {e}", flush=True)
        traceback.print_exc()
        return Response(
            content=pickle.dumps({"status": "error", "message": str(e)}),
            media_type="application/octet-stream",
            status_code=500,
        )


# ───────────────────────────────────────────────────────────────────────────

async def health_handler() -> dict:
    """Health check endpoint."""
    return {"status": "healthy", "client_id": CLIENT_ID}
