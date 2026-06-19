"""
Utility functions for Tinygrad FL client training.
"""

import numpy as np

try:
    from tinygrad import Tensor, TinyJit
except ImportError as e:
    Tensor = None
    TinyJit = None

from config import BATCH_SIZE


def cross_entropy(logits: "Tensor", labels) -> "Tensor":
    """Sparse softmax cross-entropy loss."""
    from tinygrad import Tensor
    # Handle both Tensor (from JIT) and numpy array (from non-JIT) inputs
    if isinstance(labels, Tensor):
        labels_tensor = labels
    else:
        labels_tensor = Tensor(labels)
    return logits.sparse_categorical_crossentropy(labels_tensor)


def accuracy(logits: "Tensor", labels: np.ndarray) -> float:
    """Compute classification accuracy."""
    preds = logits.argmax(axis=-1).numpy()
    return float((preds == labels).mean())


def evaluate_model(model, test_x: np.ndarray, test_y: np.ndarray) -> tuple[float, float]:
    """
    Evaluate the model on test data using batched JIT evaluation.
    
    Args:
        model: The MLP model instance
        test_x: Test features
        test_y: Test labels
    
    Returns:
        (accuracy, loss)
    """
    if Tensor is None:
        raise RuntimeError("Tinygrad not available")
    
    from status import get_current_status
    status = get_current_status()
    mem_cap = status.get("mem_capacity_bytes", 0)
    
    dynamic_batch_size = BATCH_SIZE
    if mem_cap > 0 and mem_cap <= 2 * 1024**3:
        dynamic_batch_size = max(1, BATCH_SIZE // 2)

    @TinyJit
    def jit_eval(x: Tensor) -> Tensor:
        return model(x).realize()
    
    orig_len = len(test_x)
    pad = (-orig_len) % dynamic_batch_size
    if pad:
        test_x_padded = np.concatenate(
            [test_x, np.zeros((pad, test_x.shape[1]), dtype=np.float32)]
        )
    else:
        test_x_padded = test_x
    
    with Tensor.train(mode=False):
        n_batches = len(test_x_padded) // dynamic_batch_size
        all_preds = []
        for i in range(n_batches):
            batch = Tensor(
                test_x_padded[i * dynamic_batch_size : (i + 1) * dynamic_batch_size],
                requires_grad=False,
            )
            preds = jit_eval(batch).argmax(axis=-1).numpy()
            all_preds.append(preds)
    
    final_preds = np.concatenate(all_preds)[:orig_len]
    final_accuracy = float((final_preds == test_y).mean())
    
    # Compute loss on a single forward pass (not batched to avoid complexity)
    with Tensor.train(mode=False):
        logits = model(Tensor(test_x[:orig_len], requires_grad=False))
        loss = float(cross_entropy(logits, Tensor(test_y)).numpy())
    
    return final_accuracy, loss
