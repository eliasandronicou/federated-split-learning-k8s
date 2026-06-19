"""
Split-learning training logic for the Tinygrad FL client.
"""

import time
import numpy as np

try:
    from tinygrad import Tensor, TinyJit
    from tinygrad.nn.optim import SGD
    from tinygrad.nn.state import get_parameters
except ImportError as e:
    Tensor = None
    TinyJit = None
    SGD = None
    get_parameters = None

from config import (
    MAX_EPOCHS,
    BATCH_SIZE,
    LR,
    COMPUTE_DELAY,
    CLIENT_ID,
    MIN_BATTERY_LEVEL,
)
from status import get_current_status


def train_one_round_split(
    model,
    train_x: np.ndarray,
    train_y: np.ndarray,
    cut_layer_idx: int,
    server_forward_url: str,
    global_snapshot: list[np.ndarray],
    round_id: int,
    mu_val: float = 0.0,
) -> dict:
    """Train the client-side layers using per-batch split learning.

    For each mini-batch the client:
      1. Runs the forward pass through layers ``[0, cut_layer_idx)``
      2. Sends the intermediate activations + labels to the server
      3. The server runs the remaining layers, computes loss & backward,
         and returns ``dL/d(activations)``
      4. The client back-propagates through its layers using a proxy loss

    No JIT compilation is used because the per-batch network round-trip
    dominates wall-clock time.

    Returns:
        Dictionary of training metrics.
    """
    if Tensor is None:
        raise RuntimeError("Tinygrad not available")

    status = get_current_status()
    mem_cap = status.get("mem_capacity_bytes", 0)
    cpu_cap = status.get("cpu_capacity_cores", 4.0)
    cpu_used_cores = status.get("cpu_used_cores", 0.0)
    server_runtime = 0
    
    dynamic_batch_size = BATCH_SIZE
    if mem_cap > 0 and mem_cap <= 2 * 1024**3:
        dynamic_batch_size = max(1, BATCH_SIZE // 2)
        print(f"  [Simulate] Reduced batch size to {dynamic_batch_size} due to low memory capacity")

    # CPU throttle delay (scaled by the fraction of layers computed locally)
    cpu_delay = 0.0
    available_cores = max(cpu_cap - cpu_used_cores, 0.1)
    if available_cores < 4.0:
        full_delay = 0.005 * (4.0 / available_cores)
        num_layers = len(model.layers) if hasattr(model, "layers") else 2
        layer_ratio = (cut_layer_idx / num_layers) if num_layers > 0 else 0.5
        cpu_delay = full_delay * layer_ratio

    # --- Optimizer covers only client-side layers ---
    client_params = []
    for i in range(cut_layer_idx):
        client_params.extend(get_parameters(model.layers[i]))

    if not client_params:
        # cut_layer_idx == 0 → nothing for the client to train
        return {
            "train_loss": 0.0, "train_accuracy": 0.0,
            "epochs_trained": 0, "num_samples": len(train_x),
            "framework": "tinygrad", "client_id": CLIENT_ID,
            "split_mode": True, "cut_layer_idx": cut_layer_idx,
        }

    adaptive_lr = max(LR * 0.1, LR * (0.98 ** round_id))
    opt = SGD(client_params, lr=adaptive_lr)

    # FedProx global tensors (client-side layers only)
    client_layer_indices = list(range(cut_layer_idx))
    if global_snapshot and mu_val > 0.0:
        # Extract only client-layer weights from the full snapshot
        client_snapshot = []
        w_idx = 0
        for i in range(model.num_layers):
            if i < cut_layer_idx:
                client_snapshot.append(global_snapshot[w_idx])
                client_snapshot.append(global_snapshot[w_idx + 1])
            w_idx += 2
        global_tensors = [Tensor(w, requires_grad=False) for w in client_snapshot]
    else:
        global_tensors = []

    from communication import send_activations

    # Define JIT-compiled steps for speed
    @TinyJit
    def client_forward(x: Tensor) -> Tensor:
        return model.forward_to(x, cut_layer_idx).realize()

    @TinyJit
    def client_backward(x: Tensor, grad: Tensor) -> Tensor:
        activations = model.forward_to(x, cut_layer_idx)
        proxy_loss = (activations * grad).sum()
        
        if mu_val > 0.0 and global_tensors:
            prox = Tensor(0.0)
            client_weights = model.get_weights(layer_indices=client_layer_indices)
            for c_w, g_t in zip(client_weights, global_tensors):
                diff = c_w - g_t
                prox = prox + (diff * diff).sum()
            proxy_loss = proxy_loss + (mu_val / 2.0) * prox
            
        opt.zero_grad()
        proxy_loss.backward()
        opt.step()
        return proxy_loss.realize()

    rng = np.random.default_rng()
    n = len(train_x)
    history: list[dict] = []
    activation_bytes_sent = 0

    with Tensor.train():
        for epoch in range(MAX_EPOCHS):
            # Battery check
            current_status = get_current_status()
            battery = current_status.get("battery_level", 1.0)
            if battery < MIN_BATTERY_LEVEL:
                print(f"  [Simulate] Early stopping at epoch {epoch+1} due to low battery ({battery:.1f}%)")
                break

            idx = rng.permutation(n)
            epoch_losses: list[float] = []

            for start in range(0, n - dynamic_batch_size + 1, dynamic_batch_size):
                batch_idx_arr = idx[start : start + dynamic_batch_size]
                x_batch = Tensor(train_x[batch_idx_arr], requires_grad=False)
                y_batch_np = train_y[batch_idx_arr]

                # 1. Client forward to cut layer (JIT)
                activations = client_forward(x_batch)

                # 2. Materialise activations for transmission
                activations_np = activations.numpy()
                activation_bytes_sent += activations_np.nbytes

                # 3. Send to server, receive gradient
                training_server_start_time = time.time()
                response = send_activations(
                    activations_np, y_batch_np,
                    round_id=round_id,
                    batch_idx=start // dynamic_batch_size,
                    cut_layer_idx=cut_layer_idx,
                )

                training_server_end_time = time.time()
                if response is None:
                    print(f"    [Split] Server unreachable at batch {start // dynamic_batch_size} — skipping")
                    continue

                server_runtime += max(training_server_end_time - training_server_start_time, 0)
                grad_np = response["gradients"]
                batch_loss = response.get("loss", 0.0)
                epoch_losses.append(batch_loss)

                # 4. Client backward via proxy loss (JIT)
                grad_tensor = Tensor(grad_np.astype(np.float32), requires_grad=False)
                client_backward(x_batch, grad_tensor)

                if cpu_delay > 0:
                    time.sleep(cpu_delay)

            avg_loss = float(np.mean(epoch_losses)) if epoch_losses else 0.0
            history.append({"epoch": epoch + 1, "loss": avg_loss})
            print(f"    Epoch {epoch+1}/{MAX_EPOCHS}  loss={avg_loss:.4f}  (split, cut@{cut_layer_idx})")

            if COMPUTE_DELAY > 0:
                time.sleep(COMPUTE_DELAY)

    epochs_actually_trained = len(history)
    final_loss = history[-1]["loss"] if history else 0.0

    metrics = {
        "train_loss": final_loss,
        "train_accuracy": 0.0,   # cannot compute locally in split mode
        "epochs_trained": epochs_actually_trained,
        "num_samples": n,
        "framework": "tinygrad",
        "client_id": CLIENT_ID,
        "split_mode": True,
        "cut_layer_idx": cut_layer_idx,
        "server_runtime": server_runtime,
        "activation_bytes_sent": activation_bytes_sent,
    }
    print(f"  Round summary (split): loss={final_loss:.4f}  n={n}  cut@{cut_layer_idx}")
    return metrics
