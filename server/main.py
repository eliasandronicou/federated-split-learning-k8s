"""
Federated Learning Aggregation Server - Refactored Modular Version

This server coordinates federated learning across multiple clients:
1. Receives client status updates
2. Accepts gradient uploads from clients
3. Aggregates gradients when threshold is reached
4. Pushes updated models to selected clients
5. Tracks client profiles and metrics
"""

import sys
import os
import asyncio
import logging
import uvicorn
from fastapi import FastAPI, Request

# ---------------------------------------------------------------------------
# Setup paths for imports
# ---------------------------------------------------------------------------
_SERVER_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _SERVER_DIR)

_ROOT = os.path.abspath(os.path.join(_SERVER_DIR, ".."))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "shared"))

# ---------------------------------------------------------------------------
# Local imports
# ---------------------------------------------------------------------------
from config import (
    PORT,
    HOST,
    NUM_CLIENTS,
    MLFLOW_TRACKING_URI,
    MLFLOW_EXPERIMENT_NAME,
    MODEL_NAME,
    INPUT_DIM,
    HIDDEN_DIM,
    OUTPUT_DIM,
)
import state
from api.endpoints import (
    client_status_handler,
    aggregate_weights_handler,
    submit_evaluation_handler,
    get_onnx_model_handler,
    client_profiles_handler,
    client_status_current_handler,
    health_handler,
    forward_pass_handler,
    upload_data_handler,
)
import mlflow_utils as mlflow

# ---------------------------------------------------------------------------
# Background Tasks
# ---------------------------------------------------------------------------
async def round_zero_timeout_task():
    """Background task to start Round 0 after timeout if not all clients joined."""
    from config import STARTUP_TIMEOUT_S, NUM_CLIENTS
    import state
    from core.round_manager import start_selection_and_push
    
    print(f"  [Timer] Round 0 timeout timer started for {STARTUP_TIMEOUT_S}s")
    await asyncio.sleep(STARTUP_TIMEOUT_S)
    
    registered = state.get_registered_clients()
    if len(registered) > 0:
        if state.try_end_status_gathering():
            print(f"\n  [Init] Timeout exceeded - starting with {len(registered)}/{NUM_CLIENTS} registered clients")
            asyncio.create_task(start_selection_and_push(0))

# ---------------------------------------------------------------------------
# FastAPI Application
# ---------------------------------------------------------------------------
app = FastAPI(title="Federated Learning Server")


@app.on_event("startup")
async def startup() -> None:
    """Initialize server on startup."""
    
    # Suppress health-check polling noise from Kubernetes probes
    class _HealthFilter(logging.Filter):
        def filter(self, record: logging.LogRecord) -> bool:
            return "/health" not in record.getMessage()
    
    logging.getLogger("uvicorn.access").addFilter(_HealthFilter())
    
    # Store event loop reference for async operations
    state.set_main_loop(asyncio.get_event_loop())
    
    from config import CUT_LAYER
    print("=== Federated Learning Server ===")
    print(f"  MLflow URI: {MLFLOW_TRACKING_URI}")
    print(f"  Experiment: {MLFLOW_EXPERIMENT_NAME}")
    print(f"  Model Name: {MODEL_NAME}")
    print(f"  Clients:    {NUM_CLIENTS}")
    _mode = {1.0: 'Federated Learning', 0.0: 'Server-Only (benchmark)'}.get(
        CUT_LAYER, f'SplitFed (cut={CUT_LAYER})')
    print(f"  CUT_LAYER:  {CUT_LAYER}  ({_mode})")
    
    # Initialize MLflow
    try:
        mlflow.init_mlflow()
        print("  [MLflow] Initialized successfully")
    except Exception as e:
        print(f"  [WARN] MLflow initialization failed: {e}")
    
    # Initialize global model weights
    print(f"  [Model] Initializing ({INPUT_DIM} -> {HIDDEN_DIM} -> {OUTPUT_DIM})")
    
    import protocol
    _global_weights = protocol.make_init_weights()
    
    # Check if latest_model alias exists
    latest_v = mlflow.get_alias_version(MODEL_NAME, "latest_model")
    if latest_v:
        weights = mlflow.load_onnx_weights(MODEL_NAME, "latest_model")
        if weights is not None:
            if weights[0].shape == protocol.LAYER_SHAPES["fc1.weight"]:
                _global_weights = weights
                print(f"  Loaded latest_model weights (version {latest_v}) into memory")
            else:
                print(f"  WARNING: latest_model weights shape {weights[0].shape} does not match current DATASET {protocol.LAYER_SHAPES['fc1.weight']}. Starting fresh.")
                weights = None  # Force re-registration
        
        if weights is None:
            # latest_model exists but is unloadable — re-register current init
            # weights so the alias points to a valid, loadable version.
            print("  latest_model in registry but unloadable — re-registering fresh model")
            v = mlflow.log_weights_as_onnx(
                _global_weights,
                mlflow.get_run_id(),
                MODEL_NAME,
            )
            if v is not None:
                mlflow.set_alias(MODEL_NAME, "latest_model", v)
                print(f"  Re-registered latest_model → version {v}")
            else:
                print("  WARNING: could not re-register model — alias may be stale")
    else:
        # First boot: register initial weights under latest_model only.
        # champion will be created after the first real aggregation round.
        print("  No latest_model found — registering initial model as latest_model")
        v = mlflow.log_weights_as_onnx(
            _global_weights,
            mlflow.get_run_id(),
            MODEL_NAME,
        )
        if v is not None:
            mlflow.set_alias(MODEL_NAME, "latest_model", v)
            print(f"  Registered initial model → version {v} (latest_model)")
        else:
            print("  WARNING: could not register initial model — alias not set")
    
    print("  Evaluation will use client-reported pre-training test accuracy (no server dataset needed)")
    
    state.set_global_weights(_global_weights)
    
    # Initialize aggregation state with round_start_time and server_start_time
    import time
    state.update_agg_state({
        "round": 0,
        "received": [],
        "client_ids": set(),
        "round_start_time": 0.0,
        "training_clients": [],
        "eval_clients": [],
        "server_start_time": time.time(),
    })
    
    # Start the timeout task
    asyncio.create_task(round_zero_timeout_task())
    
    print("\n[Server] Ready to accept client connections\n")


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.post("/client_status")
async def client_status(request: Request):
    """Receive client status updates."""
    return await client_status_handler(request)


@app.post("/aggregate_weights")
async def aggregate_weights(request: Request):
    """Receive gradients and trigger aggregation."""
    return await aggregate_weights_handler(request)


@app.post("/submit_evaluation")
async def submit_evaluation(request: Request):
    """Receive evaluation results from clients."""
    return await submit_evaluation_handler(request)


@app.get("/get_onnx_model")
async def get_onnx_model():
    """Return current model as ONNX."""
    return await get_onnx_model_handler()


@app.get("/client_profiles")
async def client_profiles():
    """Return client profiles for monitoring."""
    return await client_profiles_handler()


@app.get("/client_status_current")
async def client_status_current():
    """Return current client status for monitoring."""
    return await client_status_current_handler()


@app.get("/health")
async def health():
    """Health check endpoint."""
    return await health_handler()


@app.post("/forward_pass")
async def forward_pass(request: Request):
    """Split learning: receive activations, run server forward/backward, return gradients."""
    return await forward_pass_handler(request)


@app.post("/upload_data")
async def upload_data(request: Request):
    """Server-only training (benchmark): receive raw data and train locally."""
    return await upload_data_handler(request)


# ---------------------------------------------------------------------------
# Main Entry Point
# ---------------------------------------------------------------------------

def main() -> None:
    """Start the federated learning server."""
    uvicorn.run(
        app,
        host=HOST,
        port=PORT,
        log_level="info",
    )


if __name__ == "__main__":
    main()
