"""
FastAPI endpoint handlers for the Federated Learning Server.

Pure HTTP request/response handlers that delegate orchestration
to round_manager.py.
"""

import pickle
import asyncio
import traceback
from functools import wraps
from typing import Callable, Any
from fastapi import Request, Response, Query

import state
from config import NUM_CLIENTS, AGG_TIMEOUT_S
import protocol

def handle_endpoint_exceptions(func: Callable) -> Callable:
    """Decorator to catch exceptions in endpoint handlers and return a 500 Response."""
    @wraps(func)
    async def wrapper(*args, **kwargs) -> Any:
        try:
            return await func(*args, **kwargs)
        except Exception as e:
            traceback.print_exc()
            return Response(content=str(e), status_code=500)
    return wrapper


@handle_endpoint_exceptions
async def client_status_handler(request: Request) -> Response:
    """
    Handle client status updates.
    
    Clients send their resource status at startup and when significant
    changes are detected.
    """
    body = await request.body()
    payload = pickle.loads(body)  # noqa: S301
    
    client_id = payload.get("client_id", "unknown")
    is_startup = payload.get("is_startup", False)
    
    # Extract and store client IP address
    client_ip = request.client.host if request.client else "unknown"
    state.update_client_ip(client_id, client_ip)
    
    # Update client status
    state.update_client_status(client_id, payload)
    
    # Initialize client profile if this is startup
    if is_startup:
        state.update_client_profile(client_id, {
            "avg_training_time": 0.0,
            "device_capability": 0.0,
            "reliability_score": 1.0,
            "loss_contribution": 0.0,
            "rounds_participated": 0,
        })
        print(f"  [Status] Client {client_id} registered (startup)")
    else:
        print(f"  [Status] Client {client_id} sent status update")
        
    agg_state = state.get_agg_state()
    if agg_state.get("is_gathering_status", True):
        import time
        
        with state._agg_lock:
            queried = state._agg_state.get("queried_clients")
            if state._agg_state["round"] == 0 or queried is None or client_id in queried:
                state._agg_state["status_received"].add(client_id)
                status_start = state._agg_state.get("status_wait_start_time", 0.0)
                if status_start > 0:
                    elapsed = time.time() - status_start
                    state._agg_state["status_timestamps"].append(elapsed)
        
        agg_state = state.get_agg_state()
        n_recv = len(agg_state["status_received"])
        queried = agg_state.get("queried_clients")
        
        if agg_state["round"] == 0:
            expected = NUM_CLIENTS
        elif queried is not None:
            expected = len(queried)
        else:
            expected = len(state.get_registered_clients())
        
        # Proceed if all clients registered
        if n_recv >= expected:
            if state.try_end_status_gathering():
                ts_list = agg_state["status_timestamps"]
                if ts_list:
                    state.update_agg_state({"dynamic_status_timeout": max(ts_list)})
                
                print(f"\n  [Status] Threshold reached ({n_recv}/{expected}).")
                from core.round_manager import start_selection_and_push
                asyncio.create_task(start_selection_and_push(agg_state["round"]))
    
    return Response(
        content=pickle.dumps({"status": "ok"}),
        media_type="application/octet-stream",
    )


@handle_endpoint_exceptions
async def aggregate_weights_handler(request: Request) -> Response:
    """
    Handle gradient uploads from clients and trigger aggregation.
    
    When enough clients have submitted gradients, this endpoint triggers
    the aggregation workflow and pushes the updated model to clients.
    """
    body = await request.body()
    payload = protocol.parse_upload_payload(body)
    
    client_id = payload.get("client_id", "unknown")
    gradients_raw = payload.get("gradients", {})
    num_samples = int(payload.get("num_train_samples", 0))
    metrics = payload.get("metrics", {})
    round_id = int(payload.get("round_id", 0))
    
    # Convert gradient dict (layer_0, layer_1, ...) to ordered list
    if isinstance(gradients_raw, dict):
        n = len(gradients_raw)
        gradients = [gradients_raw[f"layer_{i}"] for i in range(n)]
    agg_state = state.get_agg_state()
    
    # Reject stales or out-of-phase uploads
    if agg_state.get("is_gathering_status", True) or round_id != agg_state["round"]:
        return Response(
            content=pickle.dumps({"status": "rejected_wrong_phase"}),
            media_type="application/octet-stream",
        )
    
    # Check if already received from this client
    if client_id in agg_state["client_ids"]:
        return Response(
            content=pickle.dumps({"status": "already_received"}),
            media_type="application/octet-stream",
        )
    
    # Record gradient submission
    agg_state["received"].append((client_id, gradients, num_samples, metrics))
    agg_state["client_ids"].add(client_id)
    state.update_agg_state(agg_state)
    
    # Update client timestamp and accuracy
    import time
    state.update_client_timestamp(client_id, time.time())
    
    if "pre_train_accuracy" in metrics:
        n_test = metrics.get("num_test_samples", 0)
        state.update_client_accuracy(client_id, metrics["pre_train_accuracy"], n_test)
    
    n_recv = len(agg_state["received"])

    # Three-phase threshold
    past_deadline = agg_state.get("past_deadline", False)

    import math
    from config import SELECTION_K_MIN

    N_registered = max(1, len(state.get_registered_clients()))
    K_min        = max(1, min(N_registered, math.ceil(SELECTION_K_MIN * N_registered)))

    if past_deadline:
        K_threshold  = K_min
        phase_label  = f"Phase-2 K_min={K_min}"
    else:
        tc           = agg_state.get("training_clients", [])
        K_threshold  = max(1, len(tc)) if tc else N_registered
        phase_label  = f"Phase-1 K={K_threshold}"

    round_start_time = agg_state.get("round_start_time", 0.0)
    time_elapsed     = time.time() - round_start_time if round_start_time > 0 else 0.0
    dynamic_dl       = agg_state.get("dynamic_agg_timeout", AGG_TIMEOUT_S)

    print(f"  [Upload] Received from {client_id} — round={round_id} "
          f"({n_recv}/{K_threshold} {phase_label}) [{time_elapsed:.1f}s/dl={dynamic_dl:.1f}s]")

    should_aggregate = n_recv >= K_threshold
    
    if should_aggregate and state.try_set_aggregating():
        print(f"\n  [Aggregation] Threshold reached ({n_recv}/{K_threshold})")
        from core.round_manager import trigger_aggregation_task
        current_round = await trigger_aggregation_task()

        
        return Response(
            content=pickle.dumps({
                "status": "aggregation_complete",
                "round": current_round,
            }),
            media_type="application/octet-stream",
        )
    
    return Response(
        content=pickle.dumps({"status": "received"}),
        media_type="application/octet-stream",
    )


@handle_endpoint_exceptions
async def submit_evaluation_handler(request: Request) -> Response:
    """
    Handle evaluation results from clients.
    
    Computes weighted accuracy and runs evaluation workflow.
    """
    body = await request.body()
    payload = protocol.parse_eval_payload(body)
    
    client_id = payload.get("client_id", "unknown")
    test_accuracy = float(payload.get("test_accuracy", 0.0))
    num_test_samples = int(payload.get("num_test_samples", 0))
    
    from utils import evaluate
    
    with evaluate._eval_state["lock"]:
        if client_id in evaluate._eval_state["client_ids"]:
            return Response(
                content=pickle.dumps({"status": "already_received"}),
                media_type="application/octet-stream",
            )
        
        agg_state = state.get_agg_state()
        
        if agg_state.get("is_gathering_status", True):
            return Response(
                content=pickle.dumps({"status": "rejected_wrong_phase"}),
                media_type="application/octet-stream",
            )
            
        ec = agg_state["eval_clients"]
        tc = agg_state["training_clients"]
        
        if (tc or ec) and client_id not in ec:
            return Response(
                content=pickle.dumps({"status": "not_selected_for_evaluation"}),
                media_type="application/octet-stream",
            )
        
        evaluate._eval_state["received"].append(
            (client_id, test_accuracy, num_test_samples)
        )
        evaluate._eval_state["client_ids"].add(client_id)
        n_recv = len(evaluate._eval_state["received"])
        
        if len(tc) == 0 and len(ec) == 0:
            n_exp = NUM_CLIENTS
        else:
            n_exp = len(ec)
        
        print(f"  [Eval] Received from {client_id} — "
              f"accuracy={test_accuracy:.4f} ({n_recv}/{n_exp})")
        
        # Trigger evaluation workflow if we have enough results
        if n_recv >= n_exp:
            weighted_acc = evaluate.compute_weighted_accuracy()
            print(f"  [Eval] Weighted accuracy: {weighted_acc:.4f}")
            
            await evaluate.run_evaluation_workflow(weighted_acc)
            
            return Response(
                content=pickle.dumps({
                    "status": "evaluation_complete",
                    "test_accuracy": weighted_acc,
                }),
                media_type="application/octet-stream",
            )
    
    return Response(
        content=pickle.dumps({"status": "received"}),
        media_type="application/octet-stream",
    )


@handle_endpoint_exceptions
async def get_onnx_model_handler() -> Response:
    """Return the current global model as raw ONNX bytes."""
    import mlflow_utils as mlflow
    from config import MODEL_NAME
    
    version = mlflow.get_alias_version(MODEL_NAME, "latest_model")
    onnx_bytes = mlflow.load_onnx_model(MODEL_NAME, version)
    
    return Response(content=onnx_bytes, media_type="application/octet-stream")


@handle_endpoint_exceptions
async def client_profiles_handler() -> Response:
    """Return current client profiles for monitoring."""
    profiles = state.get_client_profile()
    return Response(
        content=pickle.dumps(profiles),
        media_type="application/octet-stream",
    )


@handle_endpoint_exceptions
async def client_status_current_handler() -> Response:
    """Return current client status for monitoring."""
    status = state.get_client_status()
    return Response(
        content=pickle.dumps(status),
        media_type="application/octet-stream",
    )


async def health_handler() -> dict:
    """Health check endpoint."""
    agg_state = state.get_agg_state()
    return {
        "status": "healthy",
        "round": agg_state["round"],
        "clients_registered": len(state.get_registered_clients()),
    }


# ───────────────────────────────────────────────────────────────────────────
# Split-learning endpoints
# ───────────────────────────────────────────────────────────────────────────

@handle_endpoint_exceptions
async def forward_pass_handler(request: Request) -> Response:
    """Handle per-batch activation payloads from clients during split learning.

    Flow:
      1. Receive intermediate activations + labels from a client
      2. Run server-side forward + backward through layers [cut, N)
      3. Update server-side weights in-place (SGD)
      4. Return dL/d(activations) so the client can backward through its layers
    """
    body = await request.body()
    payload = protocol.parse_activation_payload(body)

    client_id    = payload.get("client_id", "unknown")
    round_id     = payload.get("round_id", 0)
    activations  = payload["activations"]
    labels       = payload["labels"]
    cut_layer_idx = int(payload.get("cut_layer_idx", 1))
    batch_idx     = int(payload.get("batch_idx", 0))

    from core.split_learning import server_forward_backward
    from config import SPLIT_SERVER_LR

    # Use the current global weights (may be updated concurrently by
    # multiple client batches — this is the SplitFed parallel variant).
    current_weights = state.get_global_weights()
    num_layers = len(current_weights) // 2  # each layer has weight + bias

    result = server_forward_backward(
        activations=activations,
        labels=labels,
        global_weights=current_weights,
        cut_layer_idx=cut_layer_idx,
        num_layers=num_layers,
        lr=SPLIT_SERVER_LR,
    )

    # Persist the updated server-side weights
    state.set_global_weights(result["updated_weights"])

    # Build response
    response_payload = protocol.make_split_grad_response(
        gradients=result["grad_activations"],
        loss=result["loss"],
    )

    return Response(
        content=response_payload,
        media_type="application/octet-stream",
    )


@handle_endpoint_exceptions
async def upload_data_handler(request: Request) -> Response:
    """Handle raw data uploads for server-only training (cut_layer=0.0).

    Benchmark mode: the client sends its entire dataset so the server
    can train the full model centrally.
    """
    body = await request.body()
    payload = protocol.parse_data_upload_payload(body)

    client_id = payload.get("client_id", "unknown")
    round_id  = payload.get("round_id", 0)
    features  = payload["features"]
    labels    = payload["labels"]

    print(f"  [ServerTrain] Received data from {client_id}: "
          f"{len(features)} samples for round {round_id}", flush=True)

    from core.split_learning import server_full_training_step
    from config import SPLIT_SERVER_LR

    current_weights = state.get_global_weights()
    num_layers = len(current_weights) // 2

    result = server_full_training_step(
        features=features,
        labels=labels,
        global_weights=current_weights,
        num_layers=num_layers,
        lr=SPLIT_SERVER_LR,
    )

    state.set_global_weights(result["updated_weights"])

    print(f"  [ServerTrain] Trained on {client_id}'s data — "
          f"loss={result['loss']:.4f}  acc={result['accuracy']:.4f}", flush=True)

    return Response(
        content=pickle.dumps({
            "status": "ok",
            "loss": result["loss"],
            "accuracy": result["accuracy"],
        }),
        media_type="application/octet-stream",
    )
