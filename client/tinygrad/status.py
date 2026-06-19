"""
Client status monitoring and reporting.
"""

import os
import pickle
import requests
from typing import Tuple

from config import (
    CLIENT_ID,
    SERVER_URL,
    MIN_CPU_FREE_PCT,
    MIN_MEM_FREE_PCT,
    MIN_BATTERY_LEVEL,
    CPU_CHANGE_THRESHOLD,
    MEM_CHANGE_THRESHOLD,
    BATTERY_CHANGE_THRESHOLD,
)


def get_current_status() -> dict:
    """
    Get current resource status from the sidecar metrics file or env variables.

    Returns dict with:
      cpu_capacity_cores, cpu_used_cores,
      mem_capacity_bytes, mem_used_bytes,
      battery_level,
      wireless: {distance_m, tx_power_dbm, path_loss_db, snr_db, channel_capacity_mbps, ...}
      local_dataset_size  (number of training samples on this client)
      local_epochs        (MAX_EPOCHS configured on this client)
      batch_size          (BATCH_SIZE configured on this client)
    """
    from config import MAX_EPOCHS, BATCH_SIZE, MAX_SAMPLES
    metrics_file = os.getenv("METRICS_FILE", "/var/metrics/device.json")
    
    # Try reading from sidecar metrics file first
    if os.path.exists(metrics_file):
        try:
            import json
            with open(metrics_file, "r") as f:
                metrics = json.load(f)
            return {
                "cpu_capacity_cores": float(metrics.get("cpu_capacity_cores", 4.0)),
                "cpu_used_cores":     float(metrics.get("cpu_used_cores", 0.0)),
                "mem_capacity_bytes": int(metrics.get("mem_capacity_bytes", 0)),
                "mem_used_bytes":     int(metrics.get("mem_used_bytes", 0)),
                "battery_level":      float(metrics.get("battery_level", 1.0)),
                "wireless":           metrics.get("wireless", {}),
                # Training config reported so the server can use real values in T̂_i
                "local_dataset_size": int(os.getenv("MAX_SAMPLES", str(MAX_SAMPLES))),
                "local_epochs":       int(MAX_EPOCHS),
                "batch_size":         int(BATCH_SIZE),
            }
        except Exception as e:
            print(f"  [WARN] Failed to read metrics file {metrics_file}: {e}")
    
    # Fall back to environment variables
    return {
        "cpu_capacity_cores": float(os.getenv("CPU_CAPACITY_CORES", "4.0")),
        "cpu_used_cores":     float(os.getenv("CPU_USED_CORES", "0.0")),
        "mem_capacity_bytes": int(os.getenv("MEM_CAPACITY_BYTES", "0")),
        "mem_used_bytes":     int(os.getenv("MEM_USED_BYTES", "0")),
        "battery_level":      float(os.getenv("BATTERY_LEVEL", "1.0")),
        "wireless":           {},
        "local_dataset_size": int(os.getenv("MAX_SAMPLES", str(MAX_SAMPLES))),
        "local_epochs":       int(MAX_EPOCHS),
        "batch_size":         int(BATCH_SIZE),
    }


def check_status_change(prev_status: dict, curr_status: dict) -> bool:
    """
    Check if there's a significant change in resource status.
    
    Returns True if any of the following changed significantly:
      - CPU usage changed by more than CPU_CHANGE_THRESHOLD
      - Memory usage changed by more than MEM_CHANGE_THRESHOLD
      - Battery level dropped by more than BATTERY_CHANGE_THRESHOLD
    """
    if not prev_status:
        return False
    
    # CPU change
    prev_cpu = prev_status.get("cpu_used_cores", 0.0)
    curr_cpu = curr_status.get("cpu_used_cores", 0.0)
    cpu_capacity = curr_status.get("cpu_capacity_cores", 1.0)
    if cpu_capacity > 0:
        cpu_change = abs(curr_cpu - prev_cpu) / cpu_capacity
        if cpu_change > CPU_CHANGE_THRESHOLD:
            return True
    
    # Memory change
    prev_mem = prev_status.get("mem_used_bytes", 0)
    curr_mem = curr_status.get("mem_used_bytes", 0)
    mem_capacity = curr_status.get("mem_capacity_bytes", 0)
    if mem_capacity > 0:
        mem_change = abs(curr_mem - prev_mem) / mem_capacity
        if mem_change > MEM_CHANGE_THRESHOLD:
            return True
    
    # Battery drop
    prev_battery = prev_status.get("battery_level", 1.0)
    curr_battery = curr_status.get("battery_level", 1.0)
    battery_drop = prev_battery - curr_battery
    if battery_drop > BATTERY_CHANGE_THRESHOLD:
        return True
    
    return False


def should_reject_training() -> Tuple[bool, str]:
    """
    Check if the client should reject training based on resource constraints.
    
    Returns (should_reject, reason).
    """
    status = get_current_status()
    
    cpu_cap = status.get("cpu_capacity_cores", 0.0)
    cpu_used = status.get("cpu_used_cores", 0.0)
    mem_cap = status.get("mem_capacity_bytes", 0)
    mem_used = status.get("mem_used_bytes", 0)
    battery = status.get("battery_level", 1.0)
    
    # Check CPU availability
    if cpu_cap > 0:
        cpu_free_pct = (cpu_cap - cpu_used) / cpu_cap
        if cpu_free_pct < MIN_CPU_FREE_PCT:
            return True, f"Insufficient CPU (free: {cpu_free_pct:.1%}, required: {MIN_CPU_FREE_PCT:.1%})"
    
    # Check memory availability
    if mem_cap > 0:
        mem_free_pct = (mem_cap - mem_used) / mem_cap
        if mem_free_pct < MIN_MEM_FREE_PCT:
            return True, f"Insufficient memory (free: {mem_free_pct:.1%}, required: {MIN_MEM_FREE_PCT:.1%})"
    
    # Check battery level
    if battery < MIN_BATTERY_LEVEL:
        return True, f"Low battery (current: {battery:.1f}%, required: {MIN_BATTERY_LEVEL:.1f}%)"
    
    return False, ""


def send_status(is_startup: bool = False, force: bool = False) -> None:
    """
    Send current resource status to the server.
    
    Args:
        is_startup: True if this is the initial status report at client startup
        force: True if status is being force-sent at the end of a round
    """
    status = get_current_status()
    status["client_id"] = CLIENT_ID
    status["is_startup"] = is_startup
    status["force"] = force
    
    try:
        url = f"{SERVER_URL}/client_status"
        payload = pickle.dumps(status)
        resp = requests.post(
            url,
            data=payload,
            headers={"Content-Type": "application/octet-stream"},
            timeout=30,
        )
        resp.raise_for_status()
        
        if is_startup:
            print(f"  [Status] Sent startup status to server")
        else:
            print(f"  [Status] Sent status update to server")
    except Exception as e:
        print(f"  [WARN] Failed to send status: {e}")
