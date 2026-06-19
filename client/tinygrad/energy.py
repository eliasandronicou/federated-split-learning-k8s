"""
Energy metric calculation utilities for the Tinygrad FL client.
"""

from config import P_COMP_W

def _compute_energy_metrics(status: dict, training_time_s: float) -> dict:
    """Compute E_comp from configured device power consumption and training wall time."""
    E_comp_j = P_COMP_W * training_time_s
    return {"energy_comp_j": round(E_comp_j, 4)}

def _compute_upload_energy(status: dict, model_size_mb: float = 0.4):
    """Compute upload delay and transmission energy."""
    wireless_status = status.get("wireless", {})
    tx_power_dbm = wireless_status.get("tx_power_dbm", 23.0)
    channel_capacity_mbps = wireless_status.get("channel_capacity_mbps", 20.0)

    upload_delay_s = model_size_mb / max(0.001, channel_capacity_mbps)
    P_tx_w = 10 ** ((tx_power_dbm - 30) / 10)
    E_tx_j = P_tx_w * upload_delay_s

    return {
        "upload_delay_s": upload_delay_s,
        "E_tx_j": round(E_tx_j, 4),
        "tx_power_dbm": round(tx_power_dbm, 2),
        "channel_capacity_mbps": channel_capacity_mbps,
    }
