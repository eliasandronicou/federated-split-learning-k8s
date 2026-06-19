"""
Configuration and environment variables for the Tinygrad FL client.
"""

import os
import socket
import hashlib

# ---------------------------------------------------------------------------
# Server and Client Configuration
# ---------------------------------------------------------------------------
CLIENT_ID = os.getenv("CLIENT_ID", "client-low-0")
SERVER_URL = os.getenv("SERVER_URL", "http://federated-server.mlflow.svc.cluster.local:8000")
CLIENT_PORT = int(os.getenv("CLIENT_PORT", "8001"))
DATASET = os.getenv("DATASET", "MNIST")
# ---------------------------------------------------------------------------
# Training Hyperparameters
# ---------------------------------------------------------------------------
MAX_EPOCHS = int(os.getenv("MAX_EPOCHS", "5"))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "16"))
MAX_SAMPLES = int(os.getenv("MAX_SAMPLES", "0"))
LR = float(os.getenv("LEARNING_RATE", "0.005"))
ALPHA = float(os.getenv("ALPHA", "0.5"))
VAL_PCT = float(os.getenv("VAL_PCT", "0.15"))
EARLY_STOP_PATIENCE = int(os.getenv("EARLY_STOP_PATIENCE", "2"))
MIN_EPOCHS_BEFORE_STOP = int(os.getenv("MIN_EPOCHS_BEFORE_STOP", "4"))
# ---------------------------------------------------------------------------
# Simulation Parameters
# ---------------------------------------------------------------------------
NET_DELAY = float(os.getenv("NETWORK_DELAY_S", "0"))
COMPUTE_DELAY = float(os.getenv("COMPUTE_DELAY_S", "0"))

# ---------------------------------------------------------------------------
# Aggregation Strategy
# ---------------------------------------------------------------------------
STRATEGY = os.getenv("AGGREGATION_STRATEGY", "FedAvg").lower()
FEDPROX_MU = float(os.getenv("FEDPROX_MU", "0.01"))

# ---------------------------------------------------------------------------
# Split Learning Configuration
# ---------------------------------------------------------------------------
# CUT_LAYER controls the training paradigm:
#   1.0  = Traditional Federated Learning (full model on client)
#   0.0  = Server-side training only (client sends raw features, benchmark mode)
#   0.5  = Adaptive SplitFed (server decides cut point per round)
#   Other = Fixed split at that fraction of layers
CUT_LAYER = float(os.getenv("CUT_LAYER", "1.0"))

# Server endpoint for split learning forward pass
SERVER_FORWARD_URL = os.getenv(
    "SERVER_FORWARD_URL",
    "http://federated-server.mlflow.svc.cluster.local:8000/forward_pass",
)

# ---------------------------------------------------------------------------
# Training Configuration
# ---------------------------------------------------------------------------
ROUNDS = int(os.getenv("ROUNDS", "1"))
ROUND_SYNC_TIMEOUT_S = int(os.getenv("ROUND_SYNC_TIMEOUT_S", "600"))

# ---------------------------------------------------------------------------
# Energy Computation
# ---------------------------------------------------------------------------
P_COMP_W = float(os.getenv("P_COMP_W", "5.0"))

# ---------------------------------------------------------------------------
# Resource Thresholds (for client-side rejection)
# ---------------------------------------------------------------------------
MIN_CPU_FREE_PCT = float(os.getenv("MIN_CPU_FREE_PCT", "0.01"))
MIN_MEM_FREE_PCT = float(os.getenv("MIN_MEM_FREE_PCT", "0.1"))
MIN_BATTERY_LEVEL = float(os.getenv("MIN_BATTERY_LEVEL", "0.10"))

# ---------------------------------------------------------------------------
# Status Change Detection Thresholds
# ---------------------------------------------------------------------------
CPU_CHANGE_THRESHOLD = float(os.getenv("CPU_CHANGE_THRESHOLD", "0.3"))
MEM_CHANGE_THRESHOLD = float(os.getenv("MEM_CHANGE_THRESHOLD", "0.2"))
BATTERY_CHANGE_THRESHOLD = float(os.getenv("BATTERY_CHANGE_THRESHOLD", "0.1"))

# ---------------------------------------------------------------------------
# Startup
# ---------------------------------------------------------------------------
STARTUP_DELAY = int(os.getenv("STARTUP_DELAY", "100"))

