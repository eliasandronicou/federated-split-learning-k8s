"""
Split Learning — Server-Side Forward / Backward Engine
=======================================================

Pure-numpy implementation of the server-side portion of the model for
split learning.  No ML framework dependency is needed because the server
only handles simple linear layers + cross-entropy.

Architecture contract
---------------------
The global model weights follow the protocol ordering::

    [fc1.weight, fc1.bias, fc2.weight, fc2.bias, …]

When ``cut_layer_idx = k``, the **client** runs layers ``[0, k)`` and the
**server** runs layers ``[k, N)``.

The server must:
  1. Receive intermediate activations ``A`` from the client  (shape: batch × d_k)
  2. Run a forward pass through its layers to produce logits
  3. Compute cross-entropy loss + backward pass
  4. Return ``dL/dA`` (gradient w.r.t. the cut-layer activations)
     so the client can continue its own backward pass.

The server also updates its own server-side weights using vanilla SGD.
"""

from __future__ import annotations

import threading
from typing import List, Optional

import numpy as np

import protocol
from config import SPLIT_SERVER_LR


# ───────────────────────────────────────────────────────────────────────────
# Layer primitives (numpy)
# ───────────────────────────────────────────────────────────────────────────

def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def _relu_backward(grad_out: np.ndarray, x_pre_relu: np.ndarray) -> np.ndarray:
    return grad_out * (x_pre_relu > 0).astype(np.float32)


def _softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax."""
    e = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def _cross_entropy_loss(logits: np.ndarray, labels: np.ndarray) -> float:
    """Sparse cross-entropy loss (mean over batch)."""
    probs = _softmax(logits)
    batch_size = logits.shape[0]
    log_probs = -np.log(probs[np.arange(batch_size), labels] + 1e-12)
    return float(log_probs.mean())


def _cross_entropy_grad(logits: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Gradient of sparse cross-entropy w.r.t. logits."""
    probs = _softmax(logits)
    batch_size = logits.shape[0]
    grad = probs.copy()
    grad[np.arange(batch_size), labels] -= 1.0
    return grad / batch_size


# ───────────────────────────────────────────────────────────────────────────
# Server-side model state
# ───────────────────────────────────────────────────────────────────────────

# Activation names per layer (must match MLP in client/tinygrad/main.py)
# For the default 2-layer MLP: layer 0 → relu, layer 1 → None
_ACTIVATION_MAP: dict[int, Optional[str]] = {
    0: "relu",
    1: None,
}

# Thread lock for concurrent per-batch requests from multiple clients
_server_model_lock = threading.Lock()


def get_activation_for_layer(layer_idx: int) -> Optional[str]:
    """Return the activation function name for a given layer index."""
    return _ACTIVATION_MAP.get(layer_idx)


def _forward_pass(
    x: np.ndarray,
    global_weights: list[np.ndarray],
    start_layer_idx: int,
    end_layer_idx: int,
) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """Run forward pass through a sequence of layers [start_layer_idx, end_layer_idx)."""
    pre_activations = []
    post_activations = [x]
    
    for i in range(start_layer_idx, end_layer_idx):
        w = global_weights[i * 2]
        b = global_weights[i * 2 + 1]
        z = x @ w.T + b
        pre_activations.append(z)

        act = get_activation_for_layer(i)
        if act == "relu":
            x = _relu(z)
        else:
            x = z
        post_activations.append(x)
        
    return x, pre_activations, post_activations


# ───────────────────────────────────────────────────────────────────────────
# Forward + Backward through server-side layers
# ───────────────────────────────────────────────────────────────────────────

def server_forward_backward(
    activations: np.ndarray,
    labels: np.ndarray,
    global_weights: list[np.ndarray],
    cut_layer_idx: int,
    num_layers: int,
    lr: float = SPLIT_SERVER_LR,
) -> dict:
    """Run the server-side portion of split learning.

    Args:
        activations:   Client-side output (batch × d_cut), treated as input.
        labels:        Ground-truth labels (batch,).
        global_weights: Full model weight list [w0, b0, w1, b1, …].
        cut_layer_idx: First server layer index (client ran layers [0, k)).
        num_layers:    Total number of layers in the model.
        lr:            Learning rate for server-side SGD step.

    Returns:
        dict with keys:
            ``grad_activations`` — dL/d(activations), same shape as input
            ``loss``             — scalar cross-entropy loss
            ``updated_weights``  — full weight list with server layers updated
    """
    if activations.ndim == 1:
        activations = activations.reshape(1, -1)

    activations = activations.astype(np.float32)
    labels = labels.astype(np.int32)

    # ── Extract server-side weights ──────────────────────────────────────
    # Weight list layout: [w0, b0, w1, b1, …]
    # Server layers: [cut_layer_idx, num_layers)
    server_weights: list[np.ndarray] = []
    server_biases:  list[np.ndarray] = []
    for i in range(cut_layer_idx, num_layers):
        w = global_weights[i * 2].astype(np.float32)
        b = global_weights[i * 2 + 1].astype(np.float32)
        server_weights.append(w)
        server_biases.append(b)

    n_server = len(server_weights)

    # ── Forward pass ─────────────────────────────────────────────────────
    logits, pre_activations, post_activations = _forward_pass(
        activations, global_weights, cut_layer_idx, num_layers
    )

    # ── Loss ─────────────────────────────────────────────────────────────
    loss = _cross_entropy_loss(logits, labels)

    # ── Backward pass ────────────────────────────────────────────────────
    grad = _cross_entropy_grad(logits, labels)  # dL/d(logits)

    grad_weights: list[np.ndarray] = []
    grad_biases:  list[np.ndarray] = []

    for k in reversed(range(n_server)):
        layer_idx = cut_layer_idx + k
        act = get_activation_for_layer(layer_idx)

        # Back through activation
        if act == "relu":
            grad = _relu_backward(grad, pre_activations[k])

        # Gradient w.r.t. weights & bias
        inp = post_activations[k]  # input to this linear layer
        dW = grad.T @ inp          # shape (out, in)
        db = grad.sum(axis=0)      # shape (out,)
        grad_weights.insert(0, dW)
        grad_biases.insert(0, db)

        # Gradient w.r.t. input (for next layer backward or to return to client)
        grad = grad @ server_weights[k]   # shape (batch, in)

    grad_activations = grad  # dL/d(cut-layer activations)

    # ── SGD update for server-side weights ────────────────────────────────
    updated_weights = list(global_weights)  # shallow copy
    for k in range(n_server):
        layer_idx = cut_layer_idx + k
        updated_weights[layer_idx * 2]     = (server_weights[k] - lr * grad_weights[k]).astype(np.float32)
        updated_weights[layer_idx * 2 + 1] = (server_biases[k]  - lr * grad_biases[k]).astype(np.float32)

    return {
        "grad_activations": grad_activations.astype(np.float32),
        "loss": loss,
        "updated_weights": updated_weights,
    }


def server_full_training_step(
    features: np.ndarray,
    labels: np.ndarray,
    global_weights: list[np.ndarray],
    num_layers: int,
    lr: float = SPLIT_SERVER_LR,
    batch_size: int = 64,
    epochs: int = 5,
) -> dict:
    """Full server-side training for benchmark mode (cut_layer=0.0).

    Runs the complete model on the server using the client's uploaded data.

    Returns:
        dict with ``updated_weights``, ``loss``, ``accuracy``.
    """
    features = features.astype(np.float32)
    labels = labels.astype(np.int32)
    n = len(features)

    weights = [w.copy() for w in global_weights]
    final_loss = 0.0

    for epoch in range(epochs):
        idx = np.random.permutation(n)
        epoch_losses = []

        for start in range(0, n - batch_size + 1, batch_size):
            batch_idx = idx[start : start + batch_size]
            x_batch = features[batch_idx]
            y_batch = labels[batch_idx]

            # Forward through all layers (cut_layer_idx=0 means server runs all)
            result = server_forward_backward(
                activations=x_batch,
                labels=y_batch,
                global_weights=weights,
                cut_layer_idx=0,
                num_layers=num_layers,
                lr=lr,
            )
            weights = result["updated_weights"]
            epoch_losses.append(result["loss"])

        final_loss = float(np.mean(epoch_losses)) if epoch_losses else 0.0

    # Compute accuracy
    logits, _, _ = _forward_pass(features, weights, 0, num_layers)
    preds = np.argmax(logits, axis=-1)
    accuracy = float((preds == labels).mean())

    return {
        "updated_weights": weights,
        "loss": final_loss,
        "accuracy": accuracy,
    }
