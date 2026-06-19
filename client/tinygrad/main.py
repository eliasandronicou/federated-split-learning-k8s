"""
Tinygrad Federated Learning Client - Refactored Modular Version

This client operates in an endpoint-driven manner:
1. Initializes model and data at startup
2. Starts FastAPI server to listen for model pushes
3. Trains immediately when receiving a model from the server
4. Uploads gradients back to the server
"""

import sys
import os
import uvicorn
import numpy as np
from fastapi import FastAPI, Request, Response
import pickle

# ---------------------------------------------------------------------------
# Setup paths for imports
# ---------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
sys.path.insert(0, os.path.join(_ROOT, "shared"))
sys.path.insert(0, os.path.join(_ROOT, "src"))

# ---------------------------------------------------------------------------
# Local imports
# ---------------------------------------------------------------------------
import protocol

from config import (
    CLIENT_ID,
    SERVER_URL,
    CLIENT_PORT,
    STRATEGY,
    MAX_EPOCHS,
    BATCH_SIZE,
    MAX_SAMPLES,
    LR,
    ALPHA,
    MIN_CPU_FREE_PCT,
    MIN_MEM_FREE_PCT,
    MIN_BATTERY_LEVEL,
    DATASET,
    STARTUP_DELAY,
    CUT_LAYER,
)
import client_state
from status import send_status, get_current_status
from endpoints import receive_model_handler, health_handler

# ---------------------------------------------------------------------------
# Tinygrad imports
# ---------------------------------------------------------------------------
try:
    from tinygrad import Tensor
    from tinygrad.nn import Linear
    _TINYGRAD_OK = True
except ImportError as e:
    print(f"[ERROR] Tinygrad not available: {e}")
    _TINYGRAD_OK = False
    Tensor = None
    Linear = None

# ---------------------------------------------------------------------------
# Model Definition
# ---------------------------------------------------------------------------
class MLP:
    """Generic N-layer MLP with split-learning support.

    Layers are stored in an ordered list so any prefix can be executed on the
    client while the suffix runs on the server.

    Default architecture (matches ``shared/protocol.py``):
        Flatten(784) → Linear(784→128) + bias → ReLU → Linear(128→10) + bias

    The class is intentionally kept compatible with the existing protocol:
    ``get_weights()`` / ``set_weights()`` with no extra arguments return /
    accept the same ``[w1, b1, w2, b2, …]`` list that the server expects.
    """

    def __init__(self) -> None:
        if not _TINYGRAD_OK:
            raise RuntimeError("Tinygrad not available")
        # Each entry: (Linear, activation_name_or_None)
        self._layer_defs: list[tuple] = [
            (Linear(protocol.INPUT_SIZE, protocol.HIDDEN_SIZE, bias=True), "relu"),
            (Linear(protocol.HIDDEN_SIZE, protocol.NUM_CLASSES, bias=True), None),
        ]
        # Expose layers as a plain list so tinygrad's get_state_dict / get_parameters
        # can discover them via attribute traversal.
        self.layers = [lin for lin, _ in self._layer_defs]
        self._activations = [act for _, act in self._layer_defs]

    # -- properties --------------------------------------------------------
    @property
    def num_layers(self) -> int:
        return len(self.layers)

    # -- forward -----------------------------------------------------------
    def __call__(self, x: "Tensor") -> "Tensor":
        """Full forward pass (backward-compatible)."""
        return self.forward_to(x)

    def forward_to(self, x: "Tensor", cut_layer_idx: int | None = None) -> "Tensor":
        """Forward pass through layers ``[0, cut_layer_idx)``.

        If *cut_layer_idx* is ``None`` or ``>= num_layers``, all layers are
        executed (standard FL mode).
        """
        end = self.num_layers if cut_layer_idx is None else min(cut_layer_idx, self.num_layers)
        for i in range(end):
            x = self.layers[i](x)
            act = self._activations[i]
            if act == "relu":
                x = x.relu()
        return x

    # -- weight I/O --------------------------------------------------------
    def get_weights(self, layer_indices: list[int] | None = None) -> list[np.ndarray]:
        """Return weights as a protocol-ordered list of numpy arrays.

        When *layer_indices* is ``None`` every layer is included (backward-
        compatible with the original ``get_weights()``).
        """
        indices = range(self.num_layers) if layer_indices is None else layer_indices
        result: list[np.ndarray] = []
        for i in indices:
            result.append(self.layers[i].weight.numpy())
            result.append(self.layers[i].bias.numpy())
        return result

    def set_weights(
        self,
        weights: list[np.ndarray],
        layer_indices: list[int] | None = None,
    ) -> None:
        """Load a protocol-ordered weight list into the model.

        When *layer_indices* is ``None`` every layer is set (backward-
        compatible with the original ``set_weights()``).
        """
        indices = range(self.num_layers) if layer_indices is None else layer_indices
        w_idx = 0
        for i in indices:
            w = weights[w_idx].astype(np.float32)
            b = weights[w_idx + 1].astype(np.float32)
            self.layers[i].weight = Tensor(w)
            self.layers[i].bias = Tensor(b)
            w_idx += 2

# ---------------------------------------------------------------------------
# Data Loading
# ---------------------------------------------------------------------------
def load_data():
    """Load MNIST partition for this client.

    Priority:
      1. Pre-split S3 slice  (dataset_prep job, ~3 MB, memory-safe)
      2. Full download via shared/dataset.py  (fallback)
      3. Random dummy data   (last resort)
    Arrays are returned already flattened to (N, 784).
    """
    from dataset import load_client_split
    while True:
        try:
            train_x, train_y, test_x, test_y = load_client_split(
                client_id=CLIENT_ID,
            )
            print(f"  Loaded pre-split data from S3 (train={len(train_x)})")
            if MAX_SAMPLES > 0:
                train_x = train_x[:MAX_SAMPLES]
                train_y = train_y[:MAX_SAMPLES]
            return train_x, train_y, test_x, test_y
        except Exception as e:
            print(f"[WARN] load_client_split failed ({e}), retrying in 10s…")

# ---------------------------------------------------------------------------
# FastAPI Application
# ---------------------------------------------------------------------------
app = FastAPI(title=f"FL Client {CLIENT_ID}")

@app.on_event("startup")
async def startup_event():
    """Log when FastAPI server is ready and register with server."""
    import time

    print(f"[Server] FastAPI server is now listening on port {CLIENT_PORT}", flush=True)
    print("[Init] Sending startup status to server...", flush=True)
    time.sleep(STARTUP_DELAY)
    send_status(is_startup=True)
    client_state.update_prev_status(get_current_status())

@app.post("/receive_model")
async def receive_model(request: Request):
    """Endpoint to receive model pushes from server."""
    return await receive_model_handler(request)

@app.get("/health")
async def health():
    """Health check endpoint."""
    return await health_handler()


@app.post("/round_end")
async def round_end_handler(request: Request):
    """Endpoint to trigger status update when round ends."""
    try:
        from status import send_status, get_current_status
        import client_state
        print("\n[Server] Round ended. Sending updated status to server...", flush=True)
        send_status(is_startup=False, force=True)
        client_state.update_prev_status(get_current_status())
        return Response(content=pickle.dumps({"status": "ok"}), media_type="application/octet-stream")
    except Exception as e:
        import traceback
        traceback.print_exc()
        return Response(content=str(e), status_code=500)


# ---------------------------------------------------------------------------
# Main Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    """Initialize client and start FastAPI server to receive model pushes."""
    # ── Shared hardware seed (Part 2 fix) ─────────────────────────────────
    # Must be applied BEFORE any hardware/status values are sampled so that
    # all three variant runs (oracle / adaptive / random) use identical
    # per-client device parameters (CPU capacity, RAM, battery, SNR).
    import random as _random
    _HARDWARE_SEED = abs(hash(CLIENT_ID)) % (2 ** 31) if CLIENT_ID else None
    if _HARDWARE_SEED is not None:
        np.random.seed(_HARDWARE_SEED)
        _random.seed(_HARDWARE_SEED)
    # ──────────────────────────────────────────────────────────────────────

    print(f"=== Tinygrad FL Client [{CLIENT_ID}] ===")
    print(f"  server      : {SERVER_URL}")
    print(f"  client port : {CLIENT_PORT}")
    print(f"  strategy    : {STRATEGY}")
    print(f"  epochs      : {MAX_EPOCHS}  bs={BATCH_SIZE}  lr={LR}")
    print(f"  α:            {ALPHA}")
    print(f"  dataset     : {DATASET}")
    _mode_label = {1.0: "Federated Learning", 0.0: "Server-Only (benchmark)"}.get(
        CUT_LAYER, f"SplitFed (cut={CUT_LAYER})"
    )
    print(f"  cut_layer   : {CUT_LAYER}  ({_mode_label})")
    #print(f"  Rejection thresholds: CPU≥{MIN_CPU_FREE_PCT:.0%}, MEM≥{MIN_MEM_FREE_PCT:.0%}, BAT≥{MIN_BATTERY_LEVEL:.0f}%")
    print(f"  Mode        : Endpoint-driven (server pushes models)")
    
    if not _TINYGRAD_OK:
        print("[ERROR] Cannot start - Tinygrad not available")
        return
    
    # Load data once at startup
    print("\n[Init] Loading data...")
    train_data = load_data()
    train_x, train_y, test_x, test_y = train_data
    print(f"  train={len(train_x)}  test={len(test_x)}")
    client_state.initialize_data(train_data)
    
    # Initialize model
    print("[Init] Initializing model...")
    model = MLP()
    client_state.initialize_model(model)
    
    print(f"\n[Server] Starting FastAPI on port {CLIENT_PORT}...")
    print(f"[Server] Waiting for model pushes from {SERVER_URL}\n")
    print("[Server] Will register with server once FastAPI is ready...")
    
    # Start FastAPI server (blocking)
    try:
        uvicorn.run(app, host="0.0.0.0", port=CLIENT_PORT, log_level="warning")
    except Exception as e:
        print(f"[ERROR] Failed to start FastAPI server: {e}", flush=True)
        import traceback
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
