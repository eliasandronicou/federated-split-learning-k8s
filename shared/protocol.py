"""
Federated-learning wire protocol shared by server and all clients.

Weight arrays are transmitted as pickle-serialised bytes (same pattern as the
existing monolithic src/ code so the server HTTP layer is reused without change).

Architecture contract
---------------------
All clients implement the **same** 2-layer MLP so the server can aggregate
weights without knowing which framework the client used:

  Flatten(784) → Linear(784→128) + bias → ReLU → Linear(128→10) + bias

Parameter layout (ordered list of numpy arrays):
  index 0 — fc1.weight  shape (128, 784)  float32
  index 1 — fc1.bias    shape (128,)      float32
  index 2 — fc2.weight  shape (10, 128)   float32
  index 3 — fc2.bias    shape (10,)       float32

This module provides:
- Canonical layer names / shapes for validation
- Pickle serialisation helpers
- A weight-dict ↔ list converter (server uses lists; ONNX builder needs dict)
"""

from __future__ import annotations

import os
import pickle
from typing import Dict, List

import numpy as np

# ---------------------------------------------------------------------------
# Architecture contract
# ---------------------------------------------------------------------------

LAYER_NAMES: List[str] = [
    "fc1.weight",
    "fc1.bias",
    "fc2.weight",
    "fc2.bias",
]

dataset = os.getenv("DATASET", "mnist").lower()
if dataset in ("cifar-10", "cifar10"):
    INPUT_SIZE = 3072
else:
    INPUT_SIZE = 784

HIDDEN_SIZE = 128
NUM_CLASSES = 10

LAYER_SHAPES: Dict[str, tuple] = {
    "fc1.weight": (HIDDEN_SIZE, INPUT_SIZE),
    "fc1.bias":   (HIDDEN_SIZE,),
    "fc2.weight": (NUM_CLASSES, HIDDEN_SIZE),
    "fc2.bias":   (NUM_CLASSES,),
}


# ---------------------------------------------------------------------------
# Helpers: list ↔ dict
# ---------------------------------------------------------------------------

def make_init_weights() -> List[np.ndarray]:
    """Create random initial weights for the shared MLP."""
    rng = np.random.default_rng(42)
    return [
        rng.standard_normal(LAYER_SHAPES["fc1.weight"]).astype(np.float32)
        * np.sqrt(2.0 / INPUT_SIZE),
        np.zeros(LAYER_SHAPES["fc1.bias"], dtype=np.float32),
        rng.standard_normal(LAYER_SHAPES["fc2.weight"]).astype(np.float32)
        * np.sqrt(2.0 / HIDDEN_SIZE),
        np.zeros(LAYER_SHAPES["fc2.bias"], dtype=np.float32),
    ]


# ---------------------------------------------------------------------------
# Upload / download payload helpers
# ---------------------------------------------------------------------------

def make_upload_payload(
    client_id: str,
    round_id: int,
    gradients: List[np.ndarray],
    num_train_samples: int,
    metrics: dict | None = None,
) -> bytes:
    """
    Build the payload a client POSTs to /aggregate_weights.

    Clients report pre-training accuracy separately via /report_pre_train_eval
    before training starts.  This payload carries only the gradient update.

    Fields
    ------
    gradients        : weight deltas (trained − received), keyed layer_0…
    num_train_samples: number of local training samples (for gradient weighting)
    metrics          : optional extra client metrics (wall_time, device_tier…)
    """
    payload = {
        "client_id":         client_id,
        "round_id":          round_id,
        "gradients":         {f"layer_{i}": g for i, g in enumerate(gradients)},
        "num_train_samples": num_train_samples,
        "metrics":           metrics or {},
    }
    return pickle.dumps(payload)


def parse_upload_payload(data: bytes) -> dict:
    """Server-side: unpack a client upload payload."""
    return pickle.loads(data)  # noqa: S301


def make_download_payload(
    round_id: int,
    weights: List[np.ndarray],
    model_version: str | None = None,
    training_clients: List[str] | None = None,
    eval_clients: List[str] | None = None,
    cut_layer: float | None = None,
) -> bytes:
    """
    Build the payload dict the server sends back via /get_latest_weights.
    Matches the existing client's fetch_weights_from_server_endpoint format.

    When *cut_layer* is provided (0.0–1.0), clients use it to determine
    which layers they run locally.
    """
    payload = {
        "round_id": round_id,
        "weights": {f"layer_{i}": w for i, w in enumerate(weights)},
        "model_version": model_version,
        "source": "aggregation_server",
        "training_clients": training_clients or [],
        "eval_clients": eval_clients or [],
    }
    if cut_layer is not None:
        payload["cut_layer"] = float(cut_layer)
    return pickle.dumps(payload)


def parse_download_payload(data: bytes) -> dict:
    """Client-side: unpack a server download payload."""
    raw = pickle.loads(data)  # noqa: S301
    weights_dict = raw.get("weights", {})
    n = len(weights_dict)
    weights_list = [weights_dict[f"layer_{i}"] for i in range(n)]
    return {
        "weights": weights_list,
        "round_id": raw.get("round_id"),
        "model_version": raw.get("model_version"),
        "source": raw.get("source"),
        "training_clients": raw.get("training_clients", []),
        "eval_clients": raw.get("eval_clients", []),
        "cut_layer": raw.get("cut_layer"),
    }


# ---------------------------------------------------------------------------
# Evaluation-only payload helpers
# ---------------------------------------------------------------------------

def make_eval_payload(
    client_id: str,
    test_accuracy: float,
    num_test_samples: int,
    metrics: dict | None = None,
) -> bytes:
    """
    Build the payload a client POSTs to /submit_evaluation.

    Used after the final training round: clients evaluate the latest
    aggregated model on their local test set and report accuracy only
    (no gradients, no training).
    """
    payload = {
        "client_id":        client_id,
        "test_accuracy":    float(test_accuracy),
        "num_test_samples": num_test_samples,
        "metrics":          metrics or {},
    }
    return pickle.dumps(payload)


def parse_eval_payload(data: bytes) -> dict:
    """Server-side: unpack a client evaluation payload."""
    return pickle.loads(data)  # noqa: S301


# ---------------------------------------------------------------------------
# Split-learning helpers
# ---------------------------------------------------------------------------

def compute_cut_index(cut_layer: float, num_layers: int) -> int:
    """Convert a cut_layer fraction (0.0–1.0) to an integer layer index.

    Client runs layers ``[0, cut_index)``; server runs ``[cut_index, N)``.

    Examples (N=2):
        cut_layer=1.0 → 2 (full FL, client runs all)
        cut_layer=0.5 → 1 (client runs layer 0)
        cut_layer=0.0 → 0 (server-only)
    """
    import math
    return max(0, min(num_layers, int(math.floor(cut_layer * num_layers))))


def make_activation_payload(
    client_id: str,
    round_id: int,
    activations: np.ndarray,
    labels: np.ndarray,
    batch_idx: int = 0,
    cut_layer_idx: int = 0,
) -> bytes:
    """Build the per-batch payload a client POSTs to ``/forward_pass``
    during split learning.  Contains intermediate activations and labels."""
    payload = {
        "client_id":     client_id,
        "round_id":      round_id,
        "activations":   activations,
        "labels":        labels,
        "batch_idx":     batch_idx,
        "cut_layer_idx": cut_layer_idx,
    }
    return pickle.dumps(payload)


def parse_activation_payload(data: bytes) -> dict:
    """Server-side: unpack a client activation payload."""
    return pickle.loads(data)  # noqa: S301


def make_split_grad_response(
    gradients: np.ndarray,
    loss: float,
) -> bytes:
    """Build the response the server returns after its forward+backward
    pass in split learning — the gradient w.r.t. the cut-layer activations."""
    payload = {
        "gradients": gradients,
        "loss":      float(loss),
    }
    return pickle.dumps(payload)


def parse_split_grad_response(data: bytes) -> dict:
    """Client-side: unpack the server's split-learning gradient response."""
    return pickle.loads(data)  # noqa: S301


def make_data_upload_payload(
    client_id: str,
    round_id: int,
    features: np.ndarray,
    labels: np.ndarray,
) -> bytes:
    """Build the payload for server-side training (cut_layer=0.0).

    The client sends its raw data to the server for centralised training.
    Only intended for benchmark/simulation use.
    """
    payload = {
        "client_id": client_id,
        "round_id":  round_id,
        "features":  features,
        "labels":    labels,
    }
    return pickle.dumps(payload)


def parse_data_upload_payload(data: bytes) -> dict:
    """Server-side: unpack a client data upload payload."""
    return pickle.loads(data)  # noqa: S301

