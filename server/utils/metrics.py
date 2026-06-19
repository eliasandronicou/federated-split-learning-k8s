"""
Round metrics computation for federated learning aggregation.
"""

from __future__ import annotations

import state


def _compute_server_upload_energy(model_size_mb: float = 4.0) -> float:
    """Compute server transmission energy for pushing the model to clients."""
    tx_power_dbm = 23.0
    channel_capacity_mbps = 20.0
    upload_delay_s = model_size_mb / max(0.001, channel_capacity_mbps)
    P_tx_w = 10 ** ((tx_power_dbm - 30) / 10)
    return P_tx_w * upload_delay_s


def compute_client_energy_timestamps(received: list, round_start_time: float) -> dict[str, tuple[float, float]]:
    """
    Compute energy measurement timestamps for each client.
    
    The energy window for each client is from when the model was pushed (round_start_time)
    to when the client finished training (timestamp from state).
    
    Args:
        received: List of received gradient data
        round_start_time: Timestamp when the round started (model was pushed)
    
    Returns:
        Dictionary mapping client_id -> (start_timestamp, end_timestamp)
    """
    client_timestamps = {}
    
    for client_id, _, _, metrics in received:
        end_ts = state.get_client_timestamp(client_id)
        
        if end_ts and round_start_time > 0:
            client_timestamps[client_id] = (round_start_time, end_ts)
    
    return client_timestamps


def compute_round_metrics(received: list, aggregation_time_s: float = 0.0) -> dict:
    """
    Compute metrics for the current round.
    
    Args:
        received: List of received gradient data
        aggregation_time_s: Time spent aggregating gradients on the server
    
    Returns:
        Dictionary of computed metrics
    """
    total_loss = 0.0
    total_time = 0.0
    
    total_client_energy_total = 0.0
    total_client_energy_comp = 0.0
    total_client_energy_tx = 0.0
    
    total_transmission_delay = 0.0
    server_training_time_s = 0.0
    
    client_losses = {}
    client_times = {}
    client_powers = {}
    client_energy_comp = {}
    client_energy_tx = {}
    client_transmission_delays = {}
    
    # Extra transmission energy for the server during split learning
    extra_server_energy_tx = 0.0
    
    # Server default tx power
    server_tx_power_w = 10 ** ((23.0 - 30) / 10)

    for client_id, _, _, metrics in received:
        loss = metrics.get("train_loss", 0.0)
        train_time = metrics.get("training_time_s", 0.0)
        
        # Server training time (from split learning)
        server_training_time_s += metrics.get("server_runtime", 0.0)
        
        # New energy metrics from client simulation
        energy_comp = metrics.get("energy_comp_j", 0.0)
        energy_tx = metrics.get("energy_tx_j", 0.0)
        energy_total = metrics.get("energy_total_j", 0.0)
        
        # Fallback to old metric if new ones not available
        if energy_total == 0.0:
            energy_total = metrics.get("energy_j", 0.0)
            
        # Get client's transmission power
        status = state.get_client_status().get(client_id, {})
        wireless = status.get("wireless", {})
        tx_power_dbm = float(wireless.get("tx_power_dbm", 23.0))
        tx_power_w = 10 ** ((tx_power_dbm - 30) / 10)
        
        # Compute transmission delay: server round time - client training time
        client_round_start = metrics.get("client_round_start_time", 0.0)
        server_receive_time = state.get_client_timestamp(client_id)
        
        transmission_delay = 0.0
        if server_receive_time and client_round_start > 0 and train_time > 0:
            server_round_time = server_receive_time - client_round_start
            transmission_delay = max(0.0, server_round_time - train_time)
            
        # Add transmission energy based on the calculated power (x2 for bidirectional communication)
        calculated_tx_energy = tx_power_w * transmission_delay * 2
        energy_tx += calculated_tx_energy
        energy_total += calculated_tx_energy
        
        extra_server_energy_tx += server_tx_power_w * transmission_delay * 2
        
        total_loss += loss
        total_time += train_time
        total_client_energy_total += energy_total
        total_client_energy_comp += energy_comp
        total_client_energy_tx += energy_tx
        total_transmission_delay += transmission_delay
        
        client_losses[client_id] = loss
        client_times[client_id] = train_time
        client_powers[client_id] = energy_total
        client_energy_comp[client_id] = energy_comp
        client_energy_tx[client_id] = energy_tx
        client_transmission_delays[client_id] = transmission_delay
    
    # Compute resource metrics
    client_resources = compute_resource_metrics()
    
    from config import P_COMP_W
    
    # Server computation energy (training + aggregation)
    server_energy_comp_j = (server_training_time_s + aggregation_time_s) * P_COMP_W
    
    # Server communication energy (pushing model + bidirectional communication)
    n_clients = max(1, len(received))
    server_energy_tx_j = _compute_server_upload_energy() * n_clients + extra_server_energy_tx
    
    server_energy_total_j = server_energy_comp_j + server_energy_tx_j
    
    # Total system energy
    total_system_energy_comp_j = server_energy_comp_j + total_client_energy_comp
    total_system_energy_tx_j = server_energy_tx_j + total_client_energy_tx
    total_system_energy_j = server_energy_total_j + total_client_energy_total
    
    return {
        "round_accuracy": None,
        "total_loss": total_loss,
        "client_losses": client_losses,
        "total_time_s": total_time,
        "client_times_s": client_times,
        
        # New split-up energy metrics
        "total_system_energy_j": total_system_energy_j,
        "total_system_energy_comp_j": total_system_energy_comp_j,
        "total_system_energy_tx_j": total_system_energy_tx_j,
        
        "server_energy_total_j": server_energy_total_j,
        "server_energy_comp_j": server_energy_comp_j,
        "server_energy_tx_j": server_energy_tx_j,
        
        "total_client_energy_total_j": total_client_energy_total,
        "total_client_energy_comp_j": total_client_energy_comp,
        "total_client_energy_tx_j": total_client_energy_tx,
        
        # Keep old metric names to avoid breaking MLflow scripts completely, or update them.
        "total_power_j": total_system_energy_j,
        "total_energy_comp_j": total_system_energy_comp_j,
        "total_energy_tx_j": total_system_energy_tx_j,
        
        "client_powers_j": client_powers,
        "client_energy_comp_j": client_energy_comp,
        "client_energy_tx_j": client_energy_tx,
        "total_transmission_delay_s": total_transmission_delay,
        "client_transmission_delays_s": client_transmission_delays,
        "client_resources": client_resources,
    }


def compute_resource_metrics() -> dict:
    """
    Compute normalized resource metrics for all clients.
    
    Returns:
        Dictionary mapping client_id -> resource metrics
    """
    all_status = state.get_client_status()
    
    if not all_status:
        return {}
    
    # Find max capacities for normalization
    max_cpu_capacity = 0.0
    max_mem_capacity = 0.0
    
    for status in all_status.values():
        cpu_cap = float(status.get("cpu_capacity_cores", 0.0))
        mem_cap = float(status.get("mem_capacity_bytes", 0))
        if cpu_cap > max_cpu_capacity:
            max_cpu_capacity = cpu_cap
        if mem_cap > max_mem_capacity:
            max_mem_capacity = mem_cap
    
    # Compute normalized metrics for each client
    client_resources = {}
    for cid, status in all_status.items():
        cpu_cap = float(status.get("cpu_capacity_cores", 0.0))
        cpu_used = float(status.get("cpu_used_cores", 0.0))
        mem_cap = float(status.get("mem_capacity_bytes", 0))
        mem_used = float(status.get("mem_used_bytes", 0))
        
        cpu_avail = max(cpu_cap - cpu_used, 0.0)
        mem_avail = max(mem_cap - mem_used, 0.0)
        
        cpu_free_pct = (cpu_avail / cpu_cap) if cpu_cap > 0 else 0.0
        mem_free_pct = (mem_avail / mem_cap) if mem_cap > 0 else 0.0
        
        norm_cpu = (cpu_avail / max_cpu_capacity) if max_cpu_capacity > 0 else 0.0
        norm_mem = (mem_avail / max_mem_capacity) if max_mem_capacity > 0 else 0.0
        
        client_resources[cid] = {
            "cpu_capacity_cores": cpu_cap,
            "cpu_used_cores": cpu_used,
            "cpu_available_cores": cpu_avail,
            "cpu_free_pct": cpu_free_pct,
            "mem_capacity_bytes": mem_cap,
            "mem_used_bytes": mem_used,
            "mem_available_bytes": mem_avail,
            "mem_free_pct": mem_free_pct,
            "norm_cpu": norm_cpu,
            "norm_mem": norm_mem,
        }
    
    return client_resources
