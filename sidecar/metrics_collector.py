#!/usr/bin/env python3
"""
Metrics Sidecar for FL Clients
================================

Continuously monitors and writes device metrics to a shared volume.
Supports two modes:
  - simulate: Generate realistic random metrics (default)
  - real: Fetch metrics from a real device endpoint

The main FL client reads from /var/metrics/device.json to get current
resource status for event-driven updates and rejection decisions.
"""

import json
import os
import time
import random
import sys
import numpy as np
from typing import Dict, Any

METRICS_PATH = os.getenv("METRICS_FILE", "/var/metrics/device.json")
UPDATE_INTERVAL = int(os.getenv("UPDATE_INTERVAL", "5"))
MODE = os.getenv("MODE", "simulate").lower()
DEVICE_METRICS_URL = os.getenv("DEVICE_METRICS_URL", "")

# Device tier configuration (for simulation)
DEVICE_TIER = os.getenv("DEVICE_TIER", "mid").lower()

# Tier-specific configurations
TIER_CONFIG = {
    "low": {
        "cpu_capacity": 0.5,
        "cpu_variance": (0.1, 0.4),
        "mem_capacity": 2 * 1024**3,  # 2GB
        "mem_variance": (200 * 1024**2, 1.5 * 1024**3),
        "battery_range": (30, 90),
        "battery_drain_rate": 0.5,  # % per update
    },
    "mid": {
        "cpu_capacity": 2.0,
        "cpu_variance": (0.2, 1.6),
        "mem_capacity": 4 * 1024**3,  # 4GB
        "mem_variance": (300 * 1024**2, 3 * 1024**3),
        "battery_range": (40, 95),
        "battery_drain_rate": 0.3,
    },
    "high": {
        "cpu_capacity": 4.0,
        "cpu_variance": (0.5, 3.2),
        "mem_capacity": 8 * 1024**3,  # 8GB
        "mem_variance": (500 * 1024**2, 6 * 1024**3),
        "battery_range": (50, 100),
        "battery_drain_rate": 0.2,
    },
}

# Wireless Channel Configuration
WIRELESS_CONFIG = {
    "noise_psd_dbm_hz": -174,  # dBm/Hz
    "path_loss_exponent": 2.0, # Typical for urban/suburban
    "d0": 1.0,                 # 1 meter reference distance
    "h0_db": -30,              # Reference path loss at d0 in dB
    "distance_range": (50.0, 300.0), # meters
    "tx_power_dbm_range": (23.0, 30.0), # dBm
    "bandwidth_hz": 1e6,      # 1 MHz standard channel bandwidth
}

class MetricsSimulator:
    """Simulate realistic device metrics with temporal patterns and wireless channel."""

    def __init__(self, tier: str = "mid"):
        self.config = TIER_CONFIG.get(tier, TIER_CONFIG["mid"])

        # ── Shared hardware seed (Part 2 fix) ─────────────────────────────
        # Seed from CLIENT_ID so that each client pod gets identical hardware
        # parameters across all three variant runs (oracle / adaptive / random).
        # This makes cross-run comparison of client-level metrics valid.
        _client_id = os.getenv("CLIENT_ID", "")
        HARDWARE_SEED = abs(hash(_client_id)) % (2 ** 31) if _client_id else None
        if HARDWARE_SEED is not None:
            np.random.seed(HARDWARE_SEED)
            random.seed(HARDWARE_SEED)
        # ──────────────────────────────────────────────────────────────────

        # Battery
        self.battery = random.uniform(*self.config["battery_range"])
        self.is_charging = False

        # --- CPU workload ranges (absolute, not proportional) ---
        cpu_workload_ranges = {
            "low": (0.02, 0.2),   # low-tier often near saturation
            "mid": (0.02, 0.5),
            "high": (0.02, 0.8),  # high-tier mostly idle
        }
        self.cpu_min, self.cpu_max = cpu_workload_ranges.get(tier, cpu_workload_ranges["mid"])

        self.current_cpu = random.uniform(self.cpu_min, self.cpu_max)
        self.cpu_target = self.current_cpu

        # --- Memory workload ranges (monotonic-ish) ---
        mem_workload_ranges = {
            "low": (300 * 1024**2, 1.5 * 1024**3),
            "mid": (500 * 1024**2, 3.0 * 1024**3),
            "high": (800 * 1024**2, 4.0 * 1024**3),
        }
        self.mem_min, self.mem_max = mem_workload_ranges.get(tier, mem_workload_ranges["mid"])
        self.current_mem = random.uniform(self.mem_min, self.mem_max * 0.6)

        self.step = 0

        # Wireless properties
        self.distance_m = random.uniform(*WIRELESS_CONFIG["distance_range"])
        self.tx_power_dbm = random.uniform(*WIRELESS_CONFIG["tx_power_dbm_range"])

        import math
        self.path_loss_db = (
            WIRELESS_CONFIG["h0_db"]
            - 10 * WIRELESS_CONFIG["path_loss_exponent"]
            * math.log10(self.distance_m / WIRELESS_CONFIG["d0"])
        )
        self.path_loss_linear = 10 ** (self.path_loss_db / 10)

    # ------------------------------------------------------------
    # Mobility
    # ------------------------------------------------------------
    def _update_distance(self):
        if random.random() < 0.05:  # 5% chance to move
            old = self.distance_m
            new = random.uniform(*WIRELESS_CONFIG["distance_range"])
            self.distance_m = 0.7 * old + 0.3 * new

            import math
            self.path_loss_db = (
                WIRELESS_CONFIG["h0_db"]
                - 10 * WIRELESS_CONFIG["path_loss_exponent"]
                * math.log10(self.distance_m / WIRELESS_CONFIG["d0"])
            )
            self.path_loss_linear = 10 ** (self.path_loss_db / 10)

            print(f"[Simulate] Distance changed: {old:.1f} → {self.distance_m:.1f} m", flush=True)

    # ------------------------------------------------------------
    # Wireless
    # ------------------------------------------------------------
    def _simulate_wireless(self):
        import math
        rayleigh_power = np.random.exponential(scale=1.0)

        tx_power_w = 10 ** ((self.tx_power_dbm - 30) / 10)
        noise_var_w = (
            10 ** ((WIRELESS_CONFIG["noise_psd_dbm_hz"] - 30) / 10)
            * WIRELESS_CONFIG["bandwidth_hz"]
        )

        rx_power_w = tx_power_w * self.path_loss_linear * rayleigh_power
        snr_linear = rx_power_w / noise_var_w
        snr_db = 10 * math.log10(max(1e-15, snr_linear))

        channel_capacity_bps = WIRELESS_CONFIG["bandwidth_hz"] * math.log2(1 + snr_linear)

        return rayleigh_power, snr_db, channel_capacity_bps

    # ------------------------------------------------------------
    # CPU
    # ------------------------------------------------------------
    def _simulate_cpu(self, snr_db, cap_mbps):
        # Occasional workload target shift
        if random.random() < 0.1:
            self.cpu_target = random.uniform(self.cpu_min, self.cpu_max)

        # Smooth drift toward target
        self.current_cpu += (self.cpu_target - self.current_cpu) * 0.2

        # Bursty behavior
        if random.random() < 0.01:
            self.current_cpu += random.uniform(-0.8, 0.8)

        # Wireless coupling: high throughput → more CPU
        cap_norm = min(1.0, cap_mbps / 10.0)
        self.current_cpu += 0.2 * cap_norm

        # Battery throttling
        if self.battery < 20:
            self.current_cpu *= 0.7
        if self.battery < 10:
            self.current_cpu *= 0.5

        # Noise
        self.current_cpu += random.uniform(-0.1, 0.1)
        
        # Clamp
        self.current_cpu = max(0.0, min(self.config["cpu_capacity"], self.current_cpu))
        return self.current_cpu

    # ------------------------------------------------------------
    # Memory
    # ------------------------------------------------------------
    def _simulate_memory(self, cpu_used):
        # Upward drift proportional to CPU load
        upward = (50 * 1024**2) * (cpu_used / max(0.1, self.config["cpu_capacity"]))
        upward *= random.uniform(0.5, 1.5)
        self.current_mem += upward

        # Rare GC / reclaim
        if random.random() < 0.02:
            drop = random.uniform(200 * 1024**2, 800 * 1024**2)
            self.current_mem = max(self.mem_min, self.current_mem - drop)
            #print(f"[Simulate] Memory reclaim event: {self.current_mem / 1024**2:.0f} MB", flush=True)

        # Clamp
        self.current_mem = max(self.mem_min, min(self.mem_max, self.current_mem))
        return self.current_mem

    # ------------------------------------------------------------
    # Battery
    # ------------------------------------------------------------
    def _simulate_battery(self, cpu_pct):
        if self.is_charging:
            self.battery += random.uniform(2.0, 5.0)
            if self.battery >= 100:
                self.battery = 100
                self.is_charging = False
            elif random.random() < 0.02:
                self.is_charging = False
        else:
            base = self.config["battery_drain_rate"]
            extra = 0.002 * cpu_pct
            drain = base * random.uniform(0.5, 1.5) + extra
            self.battery = max(0.0, self.battery - drain)

            if self.battery < 20 and random.random() < 0.05:
                self.is_charging = True

    # ------------------------------------------------------------
    # Main simulation
    # ------------------------------------------------------------
    def simulate_metrics(self) -> Dict[str, Any]:
        self.step += 1

        # Mobility + wireless
        self._update_distance()
        rayleigh_power, snr_db, cap_bps = self._simulate_wireless()
        cap_mbps = cap_bps / 1e6

        # CPU
        cpu_used = self._simulate_cpu(snr_db, cap_mbps)
        cpu_pct = (cpu_used / self.config["cpu_capacity"]) * 100

        # Battery
        self._simulate_battery(cpu_pct)

        # Memory
        mem_used = self._simulate_memory(cpu_used)*0.9

        return {
            "cpu_capacity_cores": self.config["cpu_capacity"],
            "cpu_used_cores": round(cpu_used, 2),
            "mem_capacity_bytes": self.config["mem_capacity"],
            "mem_used_bytes": int(mem_used),
            "battery_level": round(self.battery, 1),
            "timestamp": time.time(),
            "wireless": {
                "distance_m": round(self.distance_m, 2),
                "tx_power_dbm": round(self.tx_power_dbm, 2),
                "path_loss_db": round(self.path_loss_db, 2),
                "rayleigh_fading_power": round(rayleigh_power, 4),
                "snr_db": round(snr_db, 2),
                "channel_capacity_mbps": round(cap_mbps, 2),
            },
        }

def fetch_real_metrics() -> Dict[str, Any]:
    """Fetch metrics from a real device endpoint."""
    import requests

    if not DEVICE_METRICS_URL:
        raise ValueError("DEVICE_METRICS_URL not set for real mode")

    try:
        resp = requests.get(DEVICE_METRICS_URL, timeout=2)
        resp.raise_for_status()
        metrics = resp.json()

        # Validate required fields
        required = ["cpu_capacity_cores", "cpu_used_cores", 
                   "mem_capacity_bytes", "mem_used_bytes"]
        for field in required:
            if field not in metrics:
                raise ValueError(f"Missing required field: {field}")

        # Add timestamp if not present
        if "timestamp" not in metrics:
            metrics["timestamp"] = time.time()

        # Default battery to 100 if not provided
        if "battery_level" not in metrics:
            metrics["battery_level"] = 1.0

        return metrics

    except Exception as e:
        print(f"[Real] Error fetching metrics: {e}", flush=True)
        raise


def main():
    """Main loop: continuously update metrics file."""
    print(f"[Metrics Sidecar] Starting in {MODE} mode", flush=True)
    print(f"  Metrics file: {METRICS_PATH}", flush=True)
    print(f"  Update interval: {UPDATE_INTERVAL}s", flush=True)

    if MODE == "simulate":
        print(f"  Device tier: {DEVICE_TIER}", flush=True)
        simulator = MetricsSimulator(tier=DEVICE_TIER)
        get_metrics = simulator.simulate_metrics
    elif MODE == "real":
        print(f"  Device endpoint: {DEVICE_METRICS_URL}", flush=True)
        get_metrics = fetch_real_metrics
    else:
        print(f"[ERROR] Unknown mode: {MODE} (use 'simulate' or 'real')", flush=True)
        sys.exit(1)

    # Ensure directory exists
    os.makedirs(os.path.dirname(METRICS_PATH), exist_ok=True)

    iteration = 0
    while True:
        try:
            metrics = get_metrics()
            
            # Write atomically (write to temp, then rename)
            temp_path = f"{METRICS_PATH}.tmp"
            with open(temp_path, "w") as f:
                json.dump(metrics, f, indent=2)
            os.replace(temp_path, METRICS_PATH)

            iteration += 1
            if iteration % 12 == 0:  # Log every minute (if interval=5s)
                cpu_pct = (metrics["cpu_used_cores"] / metrics["cpu_capacity_cores"]) * 100
                mem_pct = (metrics["mem_used_bytes"] / metrics["mem_capacity_bytes"]) * 100
                w = metrics["wireless"]
                print(f"[Metrics]  CPU: {cpu_pct:.1f}%, MEM: {mem_pct:.1f}%, "
                      f"BAT: {metrics['battery_level']:.1f}%, "
                      f"DIST: {w['distance_m']}m, SNR: {w['snr_db']} dB, "
                      f"CAP: {w['channel_capacity_mbps']} Mbps",
                      flush=True)

        except Exception as e:
            print(f"[ERROR] Failed to update metrics: {e}", flush=True)

        time.sleep(UPDATE_INTERVAL)


if __name__ == "__main__":
    main()
