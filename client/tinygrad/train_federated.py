"""
Federated learning training logic for the Tinygrad FL client.
"""

import time
import numpy as np

try:
    from tinygrad import Tensor, TinyJit
    from tinygrad.nn.optim import SGD
    from tinygrad.nn.state import get_parameters, get_state_dict, load_state_dict
except ImportError as e:
    Tensor = None
    TinyJit = None
    SGD = None
    get_parameters = None
    get_state_dict = None
    load_state_dict = None

from config import (
    MAX_EPOCHS,
    BATCH_SIZE,
    LR,
    COMPUTE_DELAY,
    CLIENT_ID,
    MIN_BATTERY_LEVEL,
    VAL_PCT,
    EARLY_STOP_PATIENCE,
    MIN_EPOCHS_BEFORE_STOP,
)
from status import get_current_status
from train_utils import cross_entropy, accuracy


def train_one_round(
    model,
    train_x: np.ndarray,
    train_y: np.ndarray,
    global_snapshot: list[np.ndarray],
    round_id,
    mu_val: float = 0.0,
) -> dict:
    """
    Train the model for one round (multiple epochs) using JIT compilation.
    
    Args:
        model: The MLP model instance
        train_x: Training features
        train_y: Training labels
        global_snapshot: Snapshot of global weights (for FedProx)
    
    Returns:
        Dictionary of training metrics
    """
    if Tensor is None:
        raise RuntimeError("Tinygrad not available")
        
    status = get_current_status()
    mem_cap = status.get("mem_capacity_bytes", 0)
    mem_used = status.get("mem_used_bytes", 0)
    cpu_cap = status.get("cpu_capacity_cores", 4.0)
    cpu_used_cores = status.get("cpu_used_cores", 0.0)

    # Fetch pre-computed wireless metrics from sidecar (1 MHz channel BW, consistent with metrics_collector.py)
    wireless_status = status.get("wireless", {})
    tx_power_dbm = wireless_status.get("tx_power_dbm", 23.0)
    snr_db = wireless_status.get("snr_db", 20.0)
    channel_capacity_mbps = wireless_status.get("channel_capacity_mbps", 20.0)

    # 3. Batch size adjustments: dynamically reduce for low memory devices
    dynamic_batch_size = BATCH_SIZE
    if mem_cap > 0 and mem_cap <= 2 * 1024**3:
        dynamic_batch_size = max(1, BATCH_SIZE // 2)
        print(f"  [Simulate] Reduced batch size to {dynamic_batch_size} due to low memory capacity")

    # 1. Artificial memory caps: Fail early if simulated memory exceeds capacity
    # Simulate a sudden allocation spike proportional to batch size (e.g., 5MB per batch item)
    simulated_mem_usage = mem_used + (dynamic_batch_size * 5 * 1024 * 1024) 
    if mem_cap > 0 and simulated_mem_usage > mem_cap:
        print(f"  [Simulate] OOM Error: Simulated training memory {simulated_mem_usage/1024**2:.1f}MB exceeds capacity {mem_cap/1024**2:.1f}MB")
        return {"train_loss": float('inf'), "train_accuracy": 0.0, "epochs_trained": 0, "num_samples": 0, "framework": "tinygrad", "client_id": CLIENT_ID, "error": "OOM"}

    # 2. Artificial CPU throttling: Scale training time by CPU capacity
    # Baseline is 4.0 cores. Slower devices will have a delay per batch.
    cpu_delay = 0.0
    available_cores = max(cpu_cap - cpu_used_cores, 0.1)
    if available_cores < 4.0:
        cpu_delay = 0.005 * (4.0 / available_cores)
    
    rng = np.random.default_rng()
    
    # 4. Validation split for early stopping
    total_samples = len(train_x)
    n_val = int(total_samples * VAL_PCT)
    if n_val > 0:
        # Shuffle data before splitting to ensure representative validation set
        split_idx = rng.permutation(total_samples)
        train_x = train_x[split_idx]
        train_y = train_y[split_idx]
        val_x, val_y = train_x[-n_val:], train_y[-n_val:]
        train_x, train_y = train_x[:-n_val], train_y[:-n_val]
    else:
        # Fallback if too few samples
        val_x, val_y = train_x[:100], train_y[:100]

    n = len(train_x)
    
    # Slower learning rate decay with a minimum threshold
    adaptive_lr = max(LR * 0.1, LR * (0.98 ** round_id))
    opt = SGD(get_parameters(model), lr=adaptive_lr)
    
    # Convert global snapshot to Tensors once for JIT
    global_tensors = [Tensor(w, requires_grad=False) for w in global_snapshot] if global_snapshot else []

    # JIT-compiled train step for fixed batch sizes
    @TinyJit
    def train_step(x: Tensor, y: Tensor) -> Tensor:
        logits = model(x)
        loss = cross_entropy(logits, y)
        
        # Apply FedProx penalty inside JIT for full performance
        if mu_val > 0.0 and global_tensors:
            prox = Tensor(0.0)
            for c_w, g_t in zip(model.get_weights(), global_tensors):
                diff = c_w - g_t
                prox = prox + (diff * diff).sum()
            loss = loss + (mu_val / 2.0) * prox
            
        opt.zero_grad()
        loss.backward()
        opt.step()
        return loss.realize()
    
    # JIT-compiled eval forward pass for validation loss & accuracy
    @TinyJit
    def eval_forward_loss(x: Tensor, y: Tensor) -> Tensor:
        logits = model(x)
        return cross_entropy(logits, y).realize()

    @TinyJit
    def eval_forward_acc(x: Tensor) -> Tensor:
        return model(x).realize()
    
    history = []
    
    with Tensor.train():
        for epoch in range(MAX_EPOCHS):
            # 4. Early stopping due to low battery
            current_status = get_current_status()
            battery = current_status.get("battery_level", 1.0)
            if battery < MIN_BATTERY_LEVEL:
                print(f"  [Simulate] Early stopping at epoch {epoch+1} due to low battery ({battery:.1f}%)")
                break

            idx = rng.permutation(n)
            epoch_losses = []
            
            # Drop last incomplete batch for JIT compatibility
            for start in range(0, n - dynamic_batch_size + 1, dynamic_batch_size):
                # 5. Use sidecar's pre-computed SNR (consistent with metrics_collector.py, BW=1 MHz)
                if snr_db < 0.0:
                    print(f"    [Simulate] Channel Outage! SNR={snr_db:.1f}dB. Stopping training early.")
                    final_loss = float(np.mean(epoch_losses)) if epoch_losses else float('inf')
                    return {"train_loss": final_loss, "train_accuracy": 0.0, "epochs_trained": epoch, "num_samples": start, "framework": "tinygrad", "client_id": CLIENT_ID, "error": "Channel Outage"}
                elif snr_db < 10.0:
                    delay = 0.01 * (10.0 - snr_db)
                    time.sleep(delay)

                batch_idx = idx[start : start + dynamic_batch_size]
                x_batch = Tensor(train_x[batch_idx], requires_grad=False)
                y_batch = Tensor(train_y[batch_idx])
                
                loss_val = float(train_step(x_batch, y_batch).numpy())
                
                epoch_losses.append(loss_val)
                if cpu_delay > 0:
                    time.sleep(cpu_delay)
            
            avg_loss = float(np.mean(epoch_losses)) if epoch_losses else 0.0

            # 5. Fast Validation — compute loss only over REAL samples, not padding
            n_val_real = len(val_x)
            pad = (-n_val_real) % dynamic_batch_size
            v_x = val_x
            v_y = val_y
            if pad:
                v_x = np.concatenate([v_x, np.zeros((pad, v_x.shape[1]), dtype=np.float32)])
                # Pad labels with 0 but we weight them out of the loss below
                v_y = np.concatenate([v_y, np.zeros(pad, dtype=v_y.dtype)])

            with Tensor.train(mode=False):
                v_n_batches = len(v_x) // dynamic_batch_size
                v_losses = []
                v_counts = []  # number of real samples in each batch
                for i in range(v_n_batches):
                    bx = Tensor(v_x[i*dynamic_batch_size:(i+1)*dynamic_batch_size], requires_grad=False)
                    by = Tensor(v_y[i*dynamic_batch_size:(i+1)*dynamic_batch_size])
                    v_losses.append(float(eval_forward_loss(bx, by).numpy()))
                    
                    # Track real samples
                    start_idx = i * dynamic_batch_size
                    end_idx = min((i + 1) * dynamic_batch_size, n_val_real)
                    v_counts.append(max(0, end_idx - start_idx))

            # Weighted average: each batch loss is averaged over its real-sample count
            total_real = sum(v_counts)
            if total_real > 0 and v_losses:
                val_loss = sum(l * c for l, c in zip(v_losses, v_counts)) / total_real
            else:
                val_loss = avg_loss

            history.append({"epoch": epoch + 1, "loss": avg_loss, "val_loss": val_loss})
            print(f"    Epoch {epoch+1}/{MAX_EPOCHS}  loss={avg_loss:.4f} val_loss={val_loss:.4f}")

            # Early Stopping — save best weights so we can restore them
            if 'best_val_loss' not in locals() or val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                # Snapshot best weights (deep copy of numpy arrays via state dict)
                if get_state_dict is not None:
                    best_state = {k: v.numpy().copy() for k, v in get_state_dict(model).items()}
                else:
                    best_state = None
            else:
                patience_counter += 1
                if epoch >= MIN_EPOCHS_BEFORE_STOP and patience_counter >= EARLY_STOP_PATIENCE:
                    print(f"  [EarlyStopping] val_loss didn't improve for {EARLY_STOP_PATIENCE} epochs — stopping early.")
                    break
            
            if COMPUTE_DELAY > 0:
                time.sleep(COMPUTE_DELAY)
                
        # Always restore the best weights found during training, even if we didn't early stop
        if best_state is not None and load_state_dict is not None:
            print(f"  [TrainingEnd] Restoring best weights (val_loss={best_val_loss:.4f})")
            load_state_dict(model, {k: Tensor(v) for k, v in best_state.items()})
    
    # Evaluate on training set (proxy) with JIT
    def _jit_eval(data_x: np.ndarray, data_y: np.ndarray) -> float:
        """Run eval_forward_acc on data, padding to a BATCH_SIZE multiple."""
        orig_len = len(data_x)
        pad = (-orig_len) % dynamic_batch_size
        if pad:
            data_x = np.concatenate([data_x, np.zeros((pad, data_x.shape[1]), dtype=np.float32)])
        logits = eval_forward_acc(Tensor(data_x, requires_grad=False))
        return accuracy(logits[:orig_len], data_y)
    
    with Tensor.train(mode=False):
        eval_idx = rng.choice(len(train_x), size=min(2000, len(train_x)), replace=False)
        train_acc = _jit_eval(train_x[eval_idx], train_y[eval_idx])
    
    epochs_actually_trained = len(history)
    final_loss = history[-1]["loss"] if history else 0.0
    metrics = {
        "train_loss": final_loss,
        "train_accuracy": train_acc,
        "epochs_trained": epochs_actually_trained,
        "num_samples": n,
        "framework": "tinygrad",
        "client_id": CLIENT_ID,
    }
    
    print(f"  Round summary: loss={final_loss:.4f}  train_acc={train_acc:.4f}  n={n}")
    return metrics
