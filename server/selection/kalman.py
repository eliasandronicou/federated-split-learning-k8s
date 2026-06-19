"""
Kalman filter helpers for adaptive client selection.

Maintains per-client score estimates (S_hat) with uncertainty (P) and
process noise (Q).  Used exclusively by Variant B (Adaptive-M).
"""

from __future__ import annotations


def _kalman_init(client_id: str, sel_state: dict, P0: float) -> None:
    if "kalman" not in sel_state:
        sel_state["kalman"] = {}
    if client_id not in sel_state["kalman"]:
        sel_state["kalman"][client_id] = {
            "S_hat": 1.0, "P": P0, "Q": P0,
            "obs_count": 0, "obs_scores": [],
        }


def _latency_init(client_id: str, sel_state: dict) -> None:
    if "latency" not in sel_state:
        sel_state["latency"] = {}
    if client_id not in sel_state["latency"]:
        # delta (gamma_hist) starts at 2.0: physics model underestimates in early rounds
        # (JIT warmup, data loading overhead not modelled). Matches aggregation.py init.
        sel_state["latency"][client_id] = {"delta": 2.0, "epsilon": 0.0, "obs_count": 0}


def _kalman_predict_all(sel_state: dict, all_ids: list[str], P0: float) -> None:
    """Predict step for all clients: uncertainty P grows by Q each round."""
    from config import KALMAN_SHAT_DECAY  # e.g. 0.98 — gentle per-round decay
    for cid in all_ids:
        _kalman_init(cid, sel_state, P0)
        ks = sel_state["kalman"][cid]
        ks["P"] += ks["Q"]
        # Passive decay: unqueried clients' expected score drifts toward prior
        if ks["obs_count"] > 0:
            ks["S_hat"] = ks["S_hat"] * KALMAN_SHAT_DECAY + 1.0 * (1.0 - KALMAN_SHAT_DECAY)


def _kalman_update(sel_state: dict, client_id: str, s_obs: float, R: float) -> None:
    """Update step for a queried client."""
    from config import Q_MIN

    ks = sel_state["kalman"][client_id]
    K  = ks["P"] / (ks["P"] + R)
    resid_new = s_obs - ks["S_hat"]
    ks["S_hat"] += K * resid_new
    ks["P"]      = (1 - K) * ks["P"]
    ks["obs_count"] += 1
    ks["obs_scores"].append(s_obs)
    
    # EMA Variance for Q
    mu_resid = ks.get("mu_resid", 0.0)
    var_resid = ks.get("var_resid", 0.0)
    
    delta_resid = resid_new - mu_resid
    # Use alpha=0.1 for long-memory EMA (alpha=0.9 for old, 0.1 for new)
    mu_resid = 0.9 * mu_resid + 0.1 * resid_new
    var_resid = 0.9 * var_resid + 0.1 * (delta_resid ** 2)
    
    ks["mu_resid"] = mu_resid
    ks["var_resid"] = var_resid
    
    Q_new = 0.7 * ks["Q"] + 0.3 * var_resid
    ks["Q"] = max(Q_new, Q_MIN)
