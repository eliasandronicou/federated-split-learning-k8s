"""
ONNX conversion utilities for the federated-learning server.

The server stores and serves models exclusively in ONNX format so that
any client (tinygrad, numpy-only, PyTorch, TensorFlow) can run inference
without needing a heavy framework installed.

Architecture fixed by shared/protocol.py:
  Input : float32 (N, 784)
  fc1   : Linear(784 → 128) + bias, ReLU
  fc2   : Linear(128 → 10)  + bias
  Output: float32 (N, 10)  softmax logits

The ONNX graph is built manually with onnx.helper so that the server
does not need torch or tensorflow installed — only `onnx` + `onnxruntime`.
"""

from __future__ import annotations

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "shared"))

import tempfile
from typing import List

import numpy as np
import onnx
import onnx.helper as oh
import onnx.numpy_helper as onh
from onnx import TensorProto
import onnxruntime as ort

import protocol


# ---------------------------------------------------------------------------
# Build ONNX graph from raw weight arrays
# ---------------------------------------------------------------------------

def weights_to_onnx(weights: List[np.ndarray]) -> onnx.ModelProto:
    """Convert a flat weight list (protocol layout) to an ONNX ModelProto.

    Graph:
        input (N,784) → Gemm(fc1.weight^T, fc1.bias) → Relu
                       → Gemm(fc2.weight^T, fc2.bias) → output (N,10)

    Args:
        weights: 4-element list [fc1.weight(128,784), fc1.bias(128,),
                                  fc2.weight(10,128),  fc2.bias(10,)]

    Returns:
        onnx.ModelProto ready to be saved or logged to MLflow.
    """
    w1, b1, w2, b2 = [w.astype(np.float32) for w in weights]
    input_size = w1.shape[1]

    # ONNX Gemm:  Y = alpha * A * B + beta * C
    # Our convention: weight shape is (out, in) — same as PyTorch.
    # Gemm with transB=1 computes x @ W^T + b without pre-transposing.

    initializers = [
        onh.from_array(w1, name="fc1.weight"),
        onh.from_array(b1, name="fc1.bias"),
        onh.from_array(w2, name="fc2.weight"),
        onh.from_array(b2, name="fc2.bias"),
    ]

    nodes = [
        oh.make_node(
            "Gemm", ["input", "fc1.weight", "fc1.bias"], ["fc1_out"],
            name="gemm_fc1", transB=1,
        ),
        oh.make_node("Relu", ["fc1_out"], ["relu_out"], name="relu"),
        oh.make_node(
            "Gemm", ["relu_out", "fc2.weight", "fc2.bias"], ["output"],
            name="gemm_fc2", transB=1,
        ),
    ]

    graph = oh.make_graph(
        nodes,
        "federated_mlp",
        [oh.make_tensor_value_info("input",  TensorProto.FLOAT, [None, input_size])],
        [oh.make_tensor_value_info("output", TensorProto.FLOAT, [None, 10])],
        initializer=initializers,
    )

    model = oh.make_model(graph, opset_imports=[oh.make_opsetid("", 17)])
    model.doc_string = "Federated-learning MLP — built by onnx_utils.py"
    onnx.checker.check_model(model)
    return model


# ---------------------------------------------------------------------------
# Extract weights back from an ONNX model
# ---------------------------------------------------------------------------

def onnx_to_weights(model: onnx.ModelProto) -> List[np.ndarray]:
    """Extract the flat weight list from an ONNX graph (protocol layout).

    Args:
        model: An onnx.ModelProto produced by weights_to_onnx.

    Returns:
        4-element weight list matching protocol.LAYER_NAMES order.
    """
    init_map = {init.name: onh.to_array(init) for init in model.graph.initializer}
    return [init_map[name] for name in protocol.LAYER_NAMES]


# ---------------------------------------------------------------------------
# Inference via onnxruntime
# ---------------------------------------------------------------------------

def make_session(model: onnx.ModelProto) -> ort.InferenceSession:
    """Create an onnxruntime InferenceSession from an in-memory ONNX model."""
    with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
        f.write(model.SerializeToString())
        path = f.name
    try:
        sess = ort.InferenceSession(
            path,
            providers=["CPUExecutionProvider"],
        )
    finally:
        os.unlink(path)
    return sess


def infer(session: ort.InferenceSession, x: np.ndarray) -> np.ndarray:
    """Run a batch of inputs through an onnxruntime session.

    Args:
        session: ort.InferenceSession returned by make_session().
        x: float32 numpy array of shape (N, 784).

    Returns:
        float32 array of shape (N, 10) — raw logits.
    """
    return session.run(["output"], {"input": x.astype(np.float32)})[0]


def evaluate_onnx(
    model: onnx.ModelProto,
    images: np.ndarray,
    labels: np.ndarray,
    batch_size: int = 256,
) -> dict:
    """Evaluate an ONNX model on numpy test data.

    Args:
        model:      onnx.ModelProto with the federated MLP architecture.
        images:     float32 array (N, H, W, C) or (N, 784).
        labels:     int array (N,) with class indices 0-9.
        batch_size: mini-batch size for inference (reduces peak memory).

    Returns:
        dict with ``test_accuracy`` and ``test_loss`` (cross-entropy).
    """
    if images.ndim == 4:
        images = images.reshape(len(images), -1)
    images = images.astype(np.float32)

    session = make_session(model)
    all_logits: list[np.ndarray] = []

    for start in range(0, len(images), batch_size):
        batch = images[start : start + batch_size]
        all_logits.append(infer(session, batch))

    logits = np.concatenate(all_logits, axis=0)

    # Softmax for probability + cross-entropy loss
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp_    = np.exp(shifted)
    probs   = exp_ / exp_.sum(axis=1, keepdims=True)

    preds   = probs.argmax(axis=1)
    acc     = float((preds == labels).mean())

    clipped = np.clip(probs[np.arange(len(labels)), labels.astype(int)], 1e-7, 1.0)
    loss    = float(-np.mean(np.log(clipped)))

    cm = np.zeros((10, 10), dtype=int)
    for p, l in zip(preds, labels.astype(int)):
        cm[l, p] += 1

    return {"test_accuracy": acc, "test_loss": loss, "confusion_matrix": cm.tolist()}
