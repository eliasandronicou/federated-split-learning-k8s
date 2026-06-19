"""
Latency prediction and deadline computation.

Latency prediction model (mirrors train.py exactly):
  T_hat_i = gamma_hist * (tau_comp + tau_comm) + eps_i

  tau_comp = t_compute + t_throttle
    t_compute  = (FLOPs_per_epoch * E) / (CPU_eff * gamma_mem * gamma_bat * 1e9)
    t_throttle = n_batches * E * CPU_DELAY_SCALE * (4.0 / available_cores)
              -- per-batch CPU throttle delay, mirrors train.py exactly
  tau_comm = GRADIENT_BYTES_MB / upload_bandwidth_MBps
              -- sidecar provides Shannon-Hartley value via channel_capacity_mbps

  gamma_mem   -- memory-pressure factor [0.1, 1.0]
                 mirrors train.py batch halving at mem_cap <= 2 GB
  gamma_bat   -- battery-throttle factor {0.5, 0.7, 1.0}
                 mirrors train.py early-stop at bat < 10% / 20%
  CPU_eff     -- available_cores * CPU_GFLOPS_PER_CORE  (raw, before gamma scaling)
  FLOPs_per_epoch = d_i * MODEL_FLOPS_PER_SAMPLE
  gamma_hist  -- EWMA(T_actual / T_physics), learned from historical runtimes
  eps_i       -- additive residual = last (T_actual - gamma_hist * T_physics)

After every selection the computed T_deadline = DEADLINE_SLACK * max(T_hat)
is written directly to state.dynamic_agg_timeout so the round timer fires at
the right moment rather than waiting for a fixed timeout or all K clients.
"""

from __future__ import annotations

import math

import numpy as np


def predict_latency(
    client_id: str,
    status: dict,
    profile: dict,
    sel_state: dict,
) -> float:
    """
    Predict round latency for one client.  All inputs come from the client
    status payload (status.py -> send_status) so every field is a real
    observed value, not a server-side assumption.

    Returns seconds, clamped to [LATENCY_MIN_S, LATENCY_MAX_S].
    """
    from config import (
        MODEL_FLOPS_PER_SAMPLE, GRADIENT_BYTES_MB, CPU_GFLOPS_PER_CORE,
        CPU_DELAY_SCALE, CLIENT_LOCAL_EPOCHS, CLIENT_BATCH_SIZE,
        CLIENT_LOCAL_SAMPLES, BAT_LOW_THRESHOLD, BAT_CRITICAL_THRESHOLD,
        MEM_LOW_CAPACITY_BYTES, LATENCY_MIN_S, LATENCY_MAX_S,
    )

    # -- Dataset / training config: prefer client-reported values -----------
    d_i   = float(status.get("local_dataset_size", CLIENT_LOCAL_SAMPLES))
    if d_i <= 0:
        d_i = float(CLIENT_LOCAL_SAMPLES)
    E     = int(status.get("local_epochs", CLIENT_LOCAL_EPOCHS))
    batch = int(status.get("batch_size",   CLIENT_BATCH_SIZE))
    if batch <= 0:
        batch = CLIENT_BATCH_SIZE

    # -- gamma_mem : memory-pressure factor ---------------------------------
    # Mirrors train.py: halves batch_size when mem_capacity_bytes <= 2 GB
    mem_cap  = float(status.get("mem_capacity_bytes", MEM_LOW_CAPACITY_BYTES * 4))
    mem_used = float(status.get("mem_used_bytes", 0))
    mem_free = max(mem_cap - mem_used, 0.0)

    if mem_cap <= MEM_LOW_CAPACITY_BYTES:
        batch     = max(1, batch // 2)    # mirrors train.py half-batch reduction
        gamma_mem = 0.6                    # extra overhead on low-memory devices
    else:
        required  = MODEL_FLOPS_PER_SAMPLE * 4 * batch  # bytes for one batch
        gamma_mem = (1.0 if mem_free >= required
                     else max(math.sqrt(mem_free / required), 0.1))

    # -- gamma_bat : battery-throttle factor --------------------------------
    # Mirrors train.py: cpu throttle at bat < 0.20, hard-stop factor at < 0.10
    battery = float(status.get("battery_level", 1.0))
    if battery < BAT_CRITICAL_THRESHOLD:
        gamma_bat = 0.25
    elif battery < BAT_LOW_THRESHOLD:
        gamma_bat = 0.7
    else:
        gamma_bat = 1.0

    # -- CPU_eff : raw CPU throughput (GFLOP/s, before gamma scaling) -------
    cpu_cap         = float(status.get("cpu_capacity_cores", 4.0))
    cpu_used_cores  = float(status.get("cpu_used_cores", 0.0))
    available_cores = max(cpu_cap - cpu_used_cores, 0.1)
    CPU_eff         = available_cores * CPU_GFLOPS_PER_CORE   # GFLOP/s

    # -- FLOPs_per_epoch : total fwd+bwd FLOPs for one epoch ---------------
    FLOPs_per_epoch = d_i * MODEL_FLOPS_PER_SAMPLE

    # -- tau_comp : computation time ----------------------------------------
    # Pure compute dominated by model FLOPs, scaled by device state:
    t_compute  = (FLOPs_per_epoch * E) / max(CPU_eff * gamma_mem * gamma_bat * 1e9, 1.0)

    # Per-batch throttle delay -- mirrors train.py cpu_delay calculation:
    #   cpu_delay = CPU_DELAY_SCALE * (4.0 / available_cores)  per batch
    n_batches  = max(1, int(d_i // batch))
    t_throttle = n_batches * E * CPU_DELAY_SCALE * (4.0 / available_cores)

    tau_comp = t_compute + t_throttle

    # -- tau_comm : upload time --------------------------------------------
    # Sidecar writes Shannon-Hartley capacity as wireless.channel_capacity_mbps
    wireless = status.get("wireless", {})
    bw_mbps  = float(wireless.get("channel_capacity_mbps", 0.0))
    if bw_mbps <= 0.0:
        # Fallback: recompute from snr_db (sidecar 1 MHz default bandwidth)
        snr_db  = float(wireless.get("snr_db", 10.0))
        bw_mbps = 1e6 * math.log2(1.0 + 10.0 ** (snr_db / 10.0)) / 1e6
    rho_i    = max(bw_mbps / 8.0, 0.001)   # Mbps -> MB/s
    tau_comm = GRADIENT_BYTES_MB / rho_i

    T_physics = tau_comp + tau_comm

    # -- gamma_hist / eps_i : learned correction from historical runtimes --
    # gamma_hist = EWMA(T_actual / T_physics), starts at 1.0
    # eps_i      = last additive residual (T_actual - gamma_hist * T_physics)
    lat_state  = sel_state.get("latency", {}).get(client_id, {})
    gamma_hist = lat_state.get("delta",   1.0)
    eps_i      = lat_state.get("epsilon", 0.0)

    T_hat = gamma_hist * T_physics + eps_i
    return max(LATENCY_MIN_S, min(LATENCY_MAX_S, T_hat))


def compute_deadline(
    selected: list[str],
    statuses: dict,
    profiles: dict,
    sel_state: dict,
) -> tuple[float, dict[str, float]]:
    """
    Compute per-client predicted latencies and the round deadline.

    T_deadline = DEADLINE_SLACK * max(T_hat_i for i in selected)
    Returns (T_deadline, {client_id: T_hat_i}).
    """
    from config import DEADLINE_SLACK, LATENCY_MIN_S
    
    if not selected:
        return LATENCY_MIN_S, {}
        
    # Get median gamma for the representative multiplier
    gammas = [sel_state.get("latency", {}).get(cid, {}).get("delta", 1.0) for cid in selected]
    median_gamma = float(np.median(gammas)) if gammas else 1.0
    
    preds = {}
    for cid in selected:
        T_hat_i_own = predict_latency(cid, statuses.get(cid, {}), profiles.get(cid, {}), sel_state)
        preds[cid] = T_hat_i_own
        
    T_deadline_candidates = []
    for cid in selected:
        eps_i = sel_state.get("latency", {}).get(cid, {}).get("epsilon", 0.0)
        own_gamma = sel_state.get("latency", {}).get(cid, {}).get("delta", 1.0)
        # re-derive T_physics from T_hat = gamma * T_physics + eps_i
        T_physics = (preds[cid] - eps_i) / max(own_gamma, 1e-6)
        T_pseudo = median_gamma * T_physics + eps_i
        T_deadline_candidates.append(T_pseudo)
        
    deadline = DEADLINE_SLACK * max(T_deadline_candidates) if T_deadline_candidates else LATENCY_MIN_S
    return max(LATENCY_MIN_S, deadline), preds


def update_latency_bias(received: list, round_start_time: float) -> tuple[int, int]:
    """
    Update per-client latency bias correction after each completed round.

    For every client that responded (selected OR not):
      T_actual = server_receive_time - round_start_time  (wall-clock)
      gamma_hist: EWMA update driven by |ratio-1| — large errors shift faster.
        lr_gamma = clip(|ratio-1|, 0.10, 1.0)
      eps_i: additive residual, also EWMA-smoothed (no hard overwrite).
        eps_lr  = clip(|ratio-1|, 0.15, 1.0)
        eps_i   = (1-eps_lr)*eps_i + eps_lr*(T_actual - gamma*T_physics)
      For non-selected clients (T_pred=0): T_physics re-derived from saved status.

    For clients that were selected but did NOT respond before aggregation:
      gamma_hist *= PENALTY_FACTOR (default 2.0)
      eps_i += T_pred  (additive penalty — conservative buffer)
    """
    from config import LATENCY_MIN_S
    import state

    sel_state    = state.get_selection_state()
    T_preds      = sel_state.get("T_predictions", {})
    lat_state    = sel_state.setdefault("latency", {})
    all_statuses = state.get_client_status()

    PENALTY_FACTOR = 2.0   # multiply gamma_hist for timed-out clients
    GAMMA_MAX      = 10.0  # hard cap
    GAMMA_MIN      = 1.0   # predictions should not be over-optimistic

    received_ids = set()

    for client_id, _, _, client_metrics in received:
        received_ids.add(client_id)

        # -- Actual wall-clock latency ---------------------------------------
        end_ts = state.get_client_timestamp(client_id)
        if end_ts and round_start_time > 0:
            T_actual = max(end_ts - round_start_time, 0.1)
        else:
            T_actual = float(client_metrics.get("training_time_s", 0.0))
        if T_actual <= 0.0:
            continue

        # -- Get / init per-client state ------------------------------------
        if client_id not in lat_state:
            lat_state[client_id] = {"delta": 1.0, "epsilon": 0.0, "obs_count": 0}

        ls = lat_state[client_id]
        ls["obs_count"] = ls.get("obs_count", 0) + 1

        # -- Derive T_physics (raw physics estimate, gamma=1, eps=0) ---------
        client_status = all_statuses.get(client_id, {})
        # Temporarily zero out gamma/eps to get pure T_physics
        _saved = (ls["delta"], ls["epsilon"])
        ls["delta"]   = 1.0
        ls["epsilon"] = 0.0
        T_physics = predict_latency(
            client_id, client_status, {}, sel_state,
        )
        ls["delta"], ls["epsilon"] = _saved   # restore

        if T_physics <= 0.0:
            T_physics = max(T_actual * 0.5, LATENCY_MIN_S)

        # -- T_pred: use selection value if available, else gamma*T_physics --
        T_pred = T_preds.get(client_id, 0.0)
        if T_pred <= 0.0:
            T_pred = max(ls["delta"] * T_physics + ls["epsilon"], LATENCY_MIN_S)

        ratio     = T_actual / max(T_pred, LATENCY_MIN_S)
        error_mag = abs(ratio - 1.0)            # 0 = perfect, >1 = very wrong

        # -- Error-magnitude learning rate (bigger diff→bigger shift)
        lr_gamma = min(error_mag, 1.0)          # cap at 1.0
        lr_gamma = max(lr_gamma, 0.10)          # floor: always update at least 10%

        # -- gamma_hist EWMA update -----------------------------------------
        prev_gamma = ls["delta"]
        new_gamma  = (1.0 - lr_gamma) * prev_gamma + lr_gamma * ratio
        ls["delta"] = max(GAMMA_MIN, min(GAMMA_MAX, new_gamma))

        # -- eps_i EWMA update (smoothed, not hard-overwrite) ---------------
        eps_lr      = max(lr_gamma, 0.15)       # slightly higher floor for eps
        new_eps_raw = T_actual - ls["delta"] * T_physics   # true residual
        ls["epsilon"] = (1.0 - eps_lr) * ls["epsilon"] + eps_lr * new_eps_raw

        print(
            f"  [LatBias] {client_id}: T_actual={T_actual:.2f}s T_pred={T_pred:.2f}s "
            f"ratio={ratio:.2f} lr={lr_gamma:.2f} gamma={ls['delta']:.3f} eps={ls['epsilon']:.3f}s"
        )

    # -- Penalise selected clients that did NOT respond ----------------------
    for client_id, T_pred in T_preds.items():
        if client_id in received_ids or T_pred <= 0.0:
            continue

        if client_id not in lat_state:
            lat_state[client_id] = {"delta": 1.0, "epsilon": 0.0, "obs_count": 0}

        ls = lat_state[client_id]
        old_gamma     = ls["delta"]
        ls["delta"]   = min(old_gamma * PENALTY_FACTOR, GAMMA_MAX)
        ls["epsilon"] = ls["epsilon"] + T_pred   # grow additive term conservatively

        print(
            f"  [LatBias] {client_id}: TIMED-OUT — penalising "
            f"gamma {old_gamma:.2f} -> {ls['delta']:.2f}  eps={ls['epsilon']:.2f}s"
        )

    # Return counts so run_aggregation can pass them to log_round_metrics
    n_selected = len(T_preds)
    n_missed   = sum(1 for cid in T_preds if cid not in received_ids)

    print(
        f"  [LatBias] Round summary: {len(received_ids)} responded, "
        f"{n_missed}/{n_selected} missed "
        f"({100 * n_missed / max(n_selected, 1):.0f}%)"
    )
    return n_missed, len(received_ids)
