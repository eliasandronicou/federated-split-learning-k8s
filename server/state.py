"""
Global state management for the Federated Learning Server.
"""

import threading
import asyncio
from typing import Optional
import numpy as np

# ---------------------------------------------------------------------------
# Global Weights
# ---------------------------------------------------------------------------
global_weights: list[np.ndarray] = []
weights_lock = threading.Lock()


def get_global_weights() -> list[np.ndarray]:
    """Get the current global weights."""
    with weights_lock:
        return global_weights


def set_global_weights(weights: list[np.ndarray]) -> None:
    """Set the global weights."""
    global global_weights
    with weights_lock:
        global_weights = weights


# ---------------------------------------------------------------------------
# FedAdam State
# ---------------------------------------------------------------------------
global_m: list[np.ndarray] = []
global_v: list[np.ndarray] = []
delta_buffer: list[list[np.ndarray]] = []
fedadam_lock = threading.Lock()

def get_fedadam_state() -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Get the current global m and v moments."""
    with fedadam_lock:
        return global_m, global_v

def set_fedadam_state(m: list[np.ndarray], v: list[np.ndarray]) -> None:
    """Set the global m and v moments."""
    global global_m, global_v
    with fedadam_lock:
        global_m = m
        global_v = v

def get_delta_buffer() -> list[list[np.ndarray]]:
    """Get the buffer of recent deltas."""
    with fedadam_lock:
        return delta_buffer

def update_delta_buffer(delta: list[np.ndarray], max_size: int) -> None:
    """Add a delta to the buffer, maintaining max size."""
    global delta_buffer
    with fedadam_lock:
        delta_buffer.append(delta)
        if len(delta_buffer) > max_size:
            delta_buffer.pop(0)

def reset_fedadam_state() -> None:
    """Reset the FedAdam state."""
    global global_m, global_v, delta_buffer
    with fedadam_lock:
        global_m = []
        global_v = []
        delta_buffer = []


# ---------------------------------------------------------------------------
# Aggregation State
# ---------------------------------------------------------------------------
_agg_state = {
    "round": 0,
    "received": [],
    "client_ids": set(),
    "round_start_time": 0.0,
    "training_clients": [],
    "eval_clients": [],
    "server_start_time": 0.0,
    "round_0_started": False,
    "is_aggregating": False,
    "dynamic_agg_timeout": 0.0,
    "dynamic_status_timeout": 0.0,
    "status_received": set(),
    "status_wait_start_time": 0.0,
    "status_timestamps": [],
    "gradient_timestamps": [],
    "is_gathering_status": True,
}
_agg_lock = threading.Lock()


def get_agg_state() -> dict:
    """Get the aggregation state."""
    with _agg_lock:
        return _agg_state.copy()


def update_agg_state(updates: dict) -> None:
    """Update aggregation state with given updates."""
    with _agg_lock:
        _agg_state.update(updates)


def reset_agg_round() -> None:
    """Reset aggregation state for a new round."""
    with _agg_lock:
        _agg_state["received"] = []
        _agg_state["client_ids"] = set()
        _agg_state["round"] += 1


def try_end_status_gathering() -> bool:
    """Atomically check and exit the status gathering phase."""
    with _agg_lock:
        if not _agg_state.get("is_gathering_status", True):
            return False
        _agg_state["is_gathering_status"] = False
        return True


def try_set_aggregating() -> bool:
    """Atomically check and set the aggregating flag."""
    with _agg_lock:
        if _agg_state.get("is_aggregating", False):
            return False
        _agg_state["is_aggregating"] = True
        return True


def clear_aggregating() -> None:
    """Clear the aggregating flag."""
    with _agg_lock:
        _agg_state["is_aggregating"] = False



# ---------------------------------------------------------------------------
# Client Status and Profiles
# ---------------------------------------------------------------------------
_client_status: dict[str, dict] = {}
_client_status_lock = threading.Lock()

_client_profiles: dict[str, dict] = {}
_client_profiles_lock = threading.Lock()

_client_ips: dict[str, str] = {}
_client_ips_lock = threading.Lock()


def get_client_status(client_id: Optional[str] = None) -> dict:
    """Get status for a specific client or all clients."""
    with _client_status_lock:
        if client_id:
            return _client_status.get(client_id, {})
        return _client_status.copy()


def update_client_status(client_id: str, status: dict) -> None:
    """Update status for a specific client."""
    with _client_status_lock:
        _client_status[client_id] = status


def get_client_profile(client_id: Optional[str] = None) -> dict:
    """Get profile for a specific client or all clients."""
    with _client_profiles_lock:
        if client_id:
            return _client_profiles.get(client_id, {})
        return _client_profiles.copy()


def update_client_profile(client_id: str, profile: dict) -> None:
    """Update profile for a specific client."""
    with _client_profiles_lock:
        if client_id not in _client_profiles:
            _client_profiles[client_id] = {
                "avg_training_time": 0.0,
                "device_capability": 0.0,
                "reliability_score": 1.0,
                "loss_contribution": 0.0,
                "rounds_participated": 0,
            }
        _client_profiles[client_id].update(profile)


def get_registered_clients() -> set:
    """Get set of all registered client IDs."""
    with _client_status_lock:
        return set(_client_status.keys())


def update_client_ip(client_id: str, ip_address: str) -> None:
    """Update IP address for a specific client."""
    with _client_ips_lock:
        _client_ips[client_id] = ip_address


def get_client_ip(client_id: str) -> Optional[str]:
    """Get IP address for a specific client."""
    with _client_ips_lock:
        return _client_ips.get(client_id)


# ---------------------------------------------------------------------------
# Client Timestamps and Accuracy Tracking
# ---------------------------------------------------------------------------
_client_end_ts: dict[str, float] = {}
_client_end_ts_lock = threading.Lock()

_client_last_accuracy: dict[str, tuple[float, int]] = {}
_client_last_accuracy_lock = threading.Lock()


def update_client_timestamp(client_id: str, timestamp: float) -> None:
    """Update the end timestamp for a client."""
    with _client_end_ts_lock:
        _client_end_ts[client_id] = timestamp


def get_client_timestamp(client_id: str) -> Optional[float]:
    """Get the end timestamp for a client."""
    with _client_end_ts_lock:
        return _client_end_ts.get(client_id)


def clear_client_timestamps() -> None:
    """Clear all client timestamps."""
    with _client_end_ts_lock:
        _client_end_ts.clear()


def update_client_accuracy(client_id: str, accuracy: float, n_test: int) -> None:
    """Update the last known accuracy for a client."""
    with _client_last_accuracy_lock:
        _client_last_accuracy[client_id] = (accuracy, n_test)


def get_client_accuracy(client_id: str) -> Optional[tuple[float, int]]:
    """Get the last known accuracy for a client."""
    with _client_last_accuracy_lock:
        return _client_last_accuracy.get(client_id)


# ---------------------------------------------------------------------------
# Adaptive-M Selection State
# ---------------------------------------------------------------------------
# Persistent across FL rounds — reset only on server restart.
# Structure:
#   "kalman"   : {client_id: {"S_hat": float, "P": float, "Q": float,
#                              "obs_count": int, "obs_scores": list[float]}}
#   "prev_selected"      : list[str]   — S(t-1), top-K from last round
#   "selection_history"  : list[list[str]]  — last W rounds of selected sets
#   "pred_errors"        : list[float] — prediction errors for C_pred
#   "round_m_sizes"      : list[int]   — M(t) trajectory
#   "clusters"           : {client_id: int}  — cluster labels if available
_selection_state: dict = {}
_selection_lock = threading.Lock()


def get_selection_state() -> dict:
    """Return the selection state dict (direct reference, not a copy)."""
    with _selection_lock:
        return _selection_state


def update_selection_state(updates: dict) -> None:
    """Shallow-merge updates into the selection state."""
    with _selection_lock:
        _selection_state.update(updates)


def reset_selection_state() -> None:
    """Clear all adaptive selection state (e.g., for a fresh experiment)."""
    with _selection_lock:
        _selection_state.clear()


# ---------------------------------------------------------------------------
# Event Loop Reference
# ---------------------------------------------------------------------------
main_loop: Optional[asyncio.AbstractEventLoop] = None


def set_main_loop(loop: asyncio.AbstractEventLoop) -> None:
    """Set the main event loop reference."""
    global main_loop
    main_loop = loop


def get_main_loop() -> Optional[asyncio.AbstractEventLoop]:
    """Get the main event loop reference."""
    return main_loop
