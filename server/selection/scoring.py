"""
Composite scoring for federated learning client selection.

Three-layer architecture:
  1. System constraints  — hard veto pre-filter (battery, bandwidth, tx-power, memory)
  2. Statistical utility  — U_stat = w_dl·ΔL_norm + w_gn·‖g‖_norm + w_res·e_norm
  3. UCB explore-exploit  — Score = U_stat + c·√(ln(t) / N_i)
"""

from __future__ import annotations

import math

from .latency import predict_latency


# ── 1. System constraints (hard veto) ────────────────────────────────────


def check_system_constraints(client_id: str, status: dict) -> bool:
    """
    Return True if the client passes **all** hard system constraints.

    Checks performed (mirrors the original veto logic):
      • Battery         ≥ BAT_MIN
      • Bandwidth       ≥ BW_MIN_MBPS
      • TX power        ∈ [P_TX_MIN_W, P_TX_MAX_W]
      • Memory free     ≥ 10 %
    """
    from config import BAT_MIN, BW_MIN_MBPS, P_TX_MIN_W, P_TX_MAX_W

    battery = float(status.get("battery_level", 1.0))
    if battery < BAT_MIN:
        return False

    wireless = status.get("wireless", {})
    bw_raw = float(wireless.get("channel_capacity_mbps", 0.0))
    if bw_raw < BW_MIN_MBPS:
        return False

    tx_power_dbm = float(wireless.get("tx_power_dbm", 23.0))
    tx_power_w = 10 ** ((tx_power_dbm - 30) / 10)
    if tx_power_w < P_TX_MIN_W or tx_power_w > P_TX_MAX_W:
        return False

    mem_cap = float(status.get("mem_capacity_bytes", 1))
    mem_used = float(status.get("mem_used_bytes", 0))
    mem_free = max(mem_cap - mem_used, 0.0) / max(mem_cap, 1e-6)
    if mem_free < 0.10:
        return False

    return True


# ── 2. Statistical data utility ──────────────────────────────────────────


def _pool_refs(
    pool: list[str],
    statuses: dict,
    profiles: dict,
    sel_state: dict,
) -> tuple[float, float, float]:
    """
    Pre-compute per-pool reference values for normalization.

    Returns:
      dl_ref        : max loss_delta  in pool (floor 1e-6)  → normalises ΔL
      gn_ref        : max gradient_norm in pool (floor 1e-6)→ normalises ‖g‖
      d_ref         : max local_dataset_size in pool (1 min) → normalises d_norm in e_i
    """
    loss_deltas = [
        float(profiles.get(cid, {}).get("loss_delta", 0.0))
        for cid in pool
    ]
    dl_ref = max(loss_deltas) if any(x > 0 for x in loss_deltas) else 1e-6

    grad_norms = [
        float(profiles.get(cid, {}).get("gradient_norm", 0.0))
        for cid in pool
    ]
    gn_ref = max(grad_norms) if any(x > 0 for x in grad_norms) else 1e-6

    dataset_sizes = [
        float(statuses.get(cid, {}).get("local_dataset_size", 0.0))
        for cid in pool
    ]
    d_ref = max(dataset_sizes) if any(x > 0 for x in dataset_sizes) else 1.0

    return dl_ref, gn_ref, d_ref


def _normalised_resource(status: dict, d_ref: float) -> float:
    """
    Compute normalised resource readiness e_i ∈ [0, 1].

    Incorporates battery, CPU-free, memory-free, bandwidth, and dataset-size,
    each individually normalised to [0, 1] before averaging.  A quadratic
    penalty ramp is applied when the hardware bottleneck (min of battery,
    CPU-free, mem-free) drops below 0.30.
    """
    battery = float(status.get("battery_level", 1.0))

    cpu_cap = float(status.get("cpu_capacity_cores", 1.0))
    cpu_used = float(status.get("cpu_used_cores", 0.0))
    cpu_free = max(cpu_cap - cpu_used, 0.0) / max(cpu_cap, 1e-6)

    mem_cap = float(status.get("mem_capacity_bytes", 1))
    mem_used = float(status.get("mem_used_bytes", 0))
    mem_free = max(mem_cap - mem_used, 0.0) / max(mem_cap, 1e-6)

    wireless = status.get("wireless", {})
    bw_raw = float(wireless.get("channel_capacity_mbps", 0.0))
    bw_norm = min(bw_raw / 100.0, 1.0)            # cap at 100 Mbps → 1.0

    d_i = float(status.get("local_dataset_size", 0.0))
    d_norm = min(d_i / max(d_ref, 1.0), 1.0)

    # All five sub-signals are now in [0, 1]
    base = (battery + cpu_free + mem_free + bw_norm + d_norm) / 5.0

    hw_min = min(battery, cpu_free, mem_free)
    if hw_min < 0.30:
        # Quadratic penalty: drops to 0 at hw_min = 0.15
        base *= ((hw_min - 0.15) / 0.15) ** 2

    return max(0.0, min(base, 1.0))


def compute_statistical_utility(
    client_id: str,
    status: dict,
    profile: dict,
    dl_ref: float,
    gn_ref: float,
    d_ref: float,
    w_dl: float,
    w_gn: float,
    w_res: float,
) -> float:
    """
    Compute the statistical data utility  U_stat ∈ [0, 1].

    U_stat = w_dl · u_loss_delta + w_gn · u_grad_norm + w_res · u_resource

    Cold-start clients (no history) receive a warm-start prior instead.
    """
    from config import WARM_START_PRIOR

    loss_delta = float(profile.get("loss_delta", 0.0))
    gradient_norm = float(profile.get("gradient_norm", 0.0))
    has_history = profile.get("rounds_participated", 0) > 0

    # Cold-start: no ΔL or gradient norm available yet
    if not has_history:
        return WARM_START_PRIOR

    u_loss_delta = min(loss_delta / max(dl_ref, 1e-6), 1.0)
    u_grad_norm = min(gradient_norm / max(gn_ref, 1e-6), 1.0)
    u_resource = _normalised_resource(status, d_ref)

    return w_dl * u_loss_delta + w_gn * u_grad_norm + w_res * u_resource


# ── 3. UCB explore-exploit ───────────────────────────────────────────────


def compute_ucb_score(
    u_stat: float,
    round_id: int,
    sel_count: int,
    c: float,
) -> float:
    """
    Apply UCB exploration bonus to the statistical utility.

    Score = U_stat + c · √(ln(t) / max(N_i, 1))

    Where:
      t   = max(round_id, 1)   — current global round
      N_i = sel_count           — cumulative selection count
      c   = exploration constant (UCB_BETA from config)
    """
    t = max(round_id, 1)
    n_i = max(sel_count, 1)  # avoid division by zero; never-selected → max bonus
    return u_stat + c * math.sqrt(math.log(t) / n_i)


# ── Public API (backward-compatible) ─────────────────────────────────────


def compute_score(
    client_id: str,
    status: dict,
    profile: dict,
    sel_count: int,
    *,
    # New pool-level references injected by callers via _pool_refs
    d_ref: float = 1.0,
    dl_ref: float = 1e-6,
    gn_ref: float = 1e-6,
    round_id: int = 1,
) -> float:
    """
    Composite score for a single client.

    Three-layer architecture:
      1. check_system_constraints → veto (return 0.0)
      2. compute_statistical_utility → U_stat
      3. compute_ucb_score → final Score
    """
    from config import (
        UCB_BETA,
        SCORE_W_LOSS_DELTA, SCORE_W_GRAD_NORM, SCORE_W_RESOURCE,
    )

    # Layer 1: hard veto
    if not check_system_constraints(client_id, status):
        return 0.0

    # Layer 2: statistical data utility
    u_stat = compute_statistical_utility(
        client_id, status, profile,
        dl_ref, gn_ref, d_ref,
        SCORE_W_LOSS_DELTA, SCORE_W_GRAD_NORM, SCORE_W_RESOURCE,
    )

    # Layer 3: UCB explore-exploit
    return compute_ucb_score(u_stat, round_id, sel_count, UCB_BETA)
