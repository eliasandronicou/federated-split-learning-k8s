"""
Energy tracking for federated learning rounds.

Stores simulated energy consumption metrics (E_comp, E_tx, E_total) from clients.
Energy values are collected during aggregation and stored in-memory for:
- MLflow logging
- /energy endpoint access for DRL agents

Energy is now simulated at the client level based on:
- Computation energy: E_comp = P_comp * t_train
- Transmission energy: E_tx = P_tx * t_upload
- Total energy: E_total = E_comp + E_tx
"""

from __future__ import annotations

import threading
from typing import Any

# ---------------------------------------------------------------------------
# In-memory history  (thread-safe via _lock)
# ---------------------------------------------------------------------------

_lock = threading.Lock()

# Per-round energy data — the main data consumers (MLflow logger, DRL agent) use.
_round_energy: dict[int, dict[str, Any]] = {}


# ---------------------------------------------------------------------------
# Energy storage and management
# ---------------------------------------------------------------------------

def store_round_energy(round_id: int, energy_data: dict[str, Any]) -> None:
    """Store energy data for a round.
    
    Args:
        round_id: Current federation round
        energy_data: Dictionary containing energy metrics from aggregation
    """
    with _lock:
        _round_energy[round_id] = energy_data
    
    total_energy = energy_data.get("total_energy_j", 0.0)
    total_comp = energy_data.get("total_energy_comp_j", 0.0)
    total_tx = energy_data.get("total_energy_tx_j", 0.0)
    
    print(f"  [Energy] Round {round_id}: "
          f"E_total={total_energy:.4f}J, "
          f"E_comp={total_comp:.4f}J, "
          f"E_tx={total_tx:.4f}J")


# ---------------------------------------------------------------------------
# Read-only accessors (unchanged API for /energy endpoints)
# ---------------------------------------------------------------------------

def get_round_energy(round_id: int) -> dict[str, Any] | None:
    """Return stored energy data for a specific round (or None)."""
    with _lock:
        return _round_energy.get(round_id)


def get_all_energy() -> dict[int, dict[str, Any]]:
    """Return the full round → energy mapping (snapshot copy)."""
    with _lock:
        return dict(_round_energy)


def get_latest_energy() -> dict[str, Any] | None:
    """Return the most recent round's energy data."""
    with _lock:
        if not _round_energy:
            return None
        latest_round = max(_round_energy)
        return {"round": latest_round, **_round_energy[latest_round]}


# ---------------------------------------------------------------------------
# MLflow logging helper
# ---------------------------------------------------------------------------

def clear_energy_history() -> None:
    """Clear all stored energy data."""
    with _lock:
        _round_energy.clear()
    print("  [Energy] Cleared energy history")
