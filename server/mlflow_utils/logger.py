"""
Canonical logging layer for federated learning round metrics.
"""

from __future__ import annotations

import math
import warnings
from typing import Any

from .client  import get_client, get_run_id
from .schema  import CANONICAL_METRICS

# ---------------------------------------------------------------------------
# Module-level accumulators  (reset per run via reset_run_accumulators)
# ---------------------------------------------------------------------------

_acc_E_train:      float = 0.0
_acc_E_comm:       float = 0.0
_acc_T_wall:       float = 0.0
_acc_T_simulated:  float = 0.0

_acc_server_E_train: float = 0.0
_acc_server_E_comm:  float = 0.0
_acc_server_E_total: float = 0.0
_acc_client_E_train: float = 0.0
_acc_client_E_comm:  float = 0.0
_acc_client_E_total: float = 0.0

_last_test_acc:  float | None = None
_last_global_loss: float | None = None

def reset_run_accumulators() -> None:
    """Zero all running sums. Call when starting a new MLflow run."""
    global _acc_E_train, _acc_E_comm
    global _acc_T_wall, _acc_T_simulated
    global _last_test_acc, _last_global_loss
    global _acc_server_E_train, _acc_server_E_comm, _acc_server_E_total
    global _acc_client_E_train, _acc_client_E_comm, _acc_client_E_total
    
    _acc_E_train      = 0.0
    _acc_E_comm       = 0.0
    _acc_T_wall       = 0.0
    _acc_T_simulated  = 0.0
    _acc_server_E_train = 0.0
    _acc_server_E_comm  = 0.0
    _acc_server_E_total = 0.0
    _acc_client_E_train = 0.0
    _acc_client_E_comm  = 0.0
    _acc_client_E_total = 0.0
    _last_test_acc    = None
    _last_global_loss = None
    
    from .per_client import reset_per_client_log
    from .run_summary import reset_run_summary_log
    reset_per_client_log()
    reset_run_summary_log()

def log_round_metrics(
    round_id: int,
    *,
    # --- Model ---
    local_loss_selected: float | None = None,
    local_acc_selected:  float | None = None,
    # --- Energy ---
    E_train:   float | None = None,
    E_comm:    float | None = None,
    server_E_train: float | None = None,
    server_E_comm:  float | None = None,
    server_E_total: float | None = None,
    client_E_train: float | None = None,
    client_E_comm:  float | None = None,
    client_E_total: float | None = None,
    # --- Latency ---
    T_round_wall:      float | None = None,
    T_round_simulated: float | None = None,
    # --- Clients ---
    K_targeted:   int | None = None,
    K_actual:     int | None = None,
    n_stragglers: int | None = None,
    n_queried:    int | None = None,
    N:            int | None = None,
    # --- Per-client artifact ---
    per_client: dict | None = None,
) -> None:
    global _acc_E_train, _acc_E_comm
    global _acc_T_wall, _acc_T_simulated
    global _acc_server_E_train, _acc_server_E_comm, _acc_server_E_total
    global _acc_client_E_train, _acc_client_E_comm, _acc_client_E_total
    
    run_id = get_run_id()
    if not run_id:
        print(f"  [MLflow] No active run — skipping round {round_id} metrics")
        return

    if N is None or K_targeted is None:
        import state as _state
        from config import SELECTION_K
        client_ids = list(_state.get_registered_clients())
        if N is None:
            N = len(client_ids)
        if K_targeted is None:
            K_targeted = max(1, min(N, math.ceil(SELECTION_K * N)))

    if E_train is not None:
        _acc_E_train += E_train
    if E_comm is not None:
        _acc_E_comm += E_comm

    if server_E_train is not None:
        _acc_server_E_train += server_E_train
    if server_E_comm is not None:
        _acc_server_E_comm += server_E_comm
    if server_E_total is not None:
        _acc_server_E_total += server_E_total

    if client_E_train is not None:
        _acc_client_E_train += client_E_train
    if client_E_comm is not None:
        _acc_client_E_comm += client_E_comm
    if client_E_total is not None:
        _acc_client_E_total += client_E_total

    if T_round_wall is not None:
        _acc_T_wall += T_round_wall
    if T_round_simulated is not None:
        _acc_T_simulated += T_round_simulated

    _NAN = float("nan")

    raw: dict[str, float | None] = {
        "model/local_loss_selected":    local_loss_selected,
        "model/local_acc_selected":     local_acc_selected,
        
        "energy/E_train_cumulative":    _acc_E_train  if _acc_E_train > 0  else None,
        "energy/E_comm_cumulative":     _acc_E_comm   if _acc_E_comm  > 0  else None,
        "energy/server_E_train_cumulative": _acc_server_E_train if _acc_server_E_train > 0 else None,
        "energy/server_E_comm_cumulative":  _acc_server_E_comm  if _acc_server_E_comm > 0  else None,
        "energy/server_E_total_cumulative": _acc_server_E_total if _acc_server_E_total > 0 else None,
        "energy/client_E_train_cumulative": _acc_client_E_train if _acc_client_E_train > 0 else None,
        "energy/client_E_comm_cumulative":  _acc_client_E_comm  if _acc_client_E_comm > 0  else None,
        "energy/client_E_total_cumulative": _acc_client_E_total if _acc_client_E_total > 0 else None,
        
        "latency/T_round_wall":         T_round_wall,
        "latency/T_round_simulated":    T_round_simulated,
        "latency/T_cumulative_wall":    _acc_T_wall      if _acc_T_wall     > 0 else None,
        "latency/T_cumulative_simulated": _acc_T_simulated if _acc_T_simulated > 0 else None,
        
        "clients/K_targeted":           float(K_targeted)    if K_targeted is not None else None,
        "clients/K_actual":             float(K_actual)      if K_actual is not None else None,
        "clients/n_stragglers":         float(n_stragglers)  if n_stragglers is not None else None,
        "clients/n_queried":            float(n_queried)     if n_queried is not None else None,
    }

    if per_client is not None:
        from .per_client import log_per_client_artifact
        _n_received = sum(
            1 for cd in per_client.values()
            if cd.get("gradient_accepted") is True
        )
        derived = log_per_client_artifact(
            round_id, per_client,
            num_clients=N or 0,
            n_received=_n_received,
        )
        raw.update({k: v for k, v in derived.items() if k not in raw or raw[k] is None})

    summary_metrics = {k: (v if v is not None else _NAN) for k, v in raw.items()}
    from .run_summary import log_run_summary_artifact
    log_run_summary_artifact(round_id, summary_metrics)

    for key in raw:
        if key not in CANONICAL_METRICS:
            warnings.warn(
                f"[MLflow schema] Key '{key}' is not in CANONICAL_METRICS — logging anyway",
                stacklevel=2,
            )

    metrics_to_log: dict[str, float] = {}
    n_nan = 0
    for key, val in raw.items():
        if val is None:
            fval = _NAN
            n_nan += 1
        else:
            fval = float(val)
        metrics_to_log[key] = fval

    client = get_client()
    for k, v in metrics_to_log.items():
        try:
            client.log_metric(run_id, k, v, step=round_id)
        except Exception as exc:
            print(f"  [MLflow] Failed to log {k}={v}: {exc}")

    n_total = len(metrics_to_log)
    print(f"  [MLflow] Round {round_id}: {n_total} metrics logged, "
          f"{n_nan} as NaN (missing)")

def log_aggregate_metrics(round_id: int, *, test_acc: float | None = None,
                          global_loss: float | None = None) -> None:
    global _last_test_acc, _last_global_loss

    run_id = get_run_id()
    if not run_id:
        return

    acc  = test_acc  if test_acc  is not None else _last_test_acc
    loss = global_loss if global_loss is not None else _last_global_loss
    if test_acc is not None:
        _last_test_acc = test_acc
    if global_loss is not None:
        _last_global_loss = global_loss

    _NAN = float("nan")

    agg: dict[str, float] = {
        "model/test_acc":           acc    if acc   is not None else _NAN,
        "model/global_loss":        loss   if loss  is not None else _NAN,
    }

    client = get_client()
    for k, v in agg.items():
        try:
            client.log_metric(run_id, k, v, step=round_id)
        except Exception as exc:
            print(f"  [MLflow] Failed to log aggregate {k}={v}: {exc}")

    from .run_summary import log_run_summary_artifact
    log_run_summary_artifact(round_id, agg)

    print(f"  [MLflow] Aggregate metrics logged at step {round_id} ({len(agg)} keys)")
