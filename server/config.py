"""
Configuration and environment variables for the Federated Learning Server.
"""

import os

# ---------------------------------------------------------------------------
# Server Configuration
# ---------------------------------------------------------------------------
PORT = int(os.getenv("PORT", "8000"))
HOST = os.getenv("HOST", "0.0.0.0")

# ---------------------------------------------------------------------------
# Federated Learning Parameters
# ---------------------------------------------------------------------------
NUM_CLIENTS = int(os.getenv("NUM_CLIENTS", "8"))
P_COMP_W = float(os.getenv("P_COMP_W", "10.0"))
EVAL_ROUNDS = int(os.getenv("EVAL_ROUNDS", "10"))
TOTAL_ROUNDS = int(os.getenv("TOTAL_ROUNDS", "10"))
AGG_TIMEOUT_S = int(os.getenv("AGGREGATION_TIMEOUT", "300"))
STARTUP_TIMEOUT_S = int(os.getenv("STARTUP_TIMEOUT_S", "40"))
MAX_STATUS_TIMEOUT_S = int(os.getenv("MAX_STATUS_TIMEOUT", "20"))
MIN_TIMEOUT_S = int(os.getenv("MIN_STATUS_TIMEOUT", "10"))

# ---------------------------------------------------------------------------
# Client Selection Strategies
# ---------------------------------------------------------------------------
TRAINING_SELECTION_STRATEGY = os.getenv("TRAINING_SELECTION_STRATEGY", "select_all")
EVAL_SELECTION_STRATEGY = os.getenv("EVAL_SELECTION_STRATEGY", "select_all")

# HARD VETO constraints for client selection
BAT_MIN = float(os.getenv("BAT_MIN", "0.15"))
BW_MIN_MBPS = float(os.getenv("BW_MIN_MBPS", "1.0"))
P_TX_MIN_W = float(os.getenv("P_TX_MIN_W", "0.01"))  # 10 mW
P_TX_MAX_W = float(os.getenv("P_TX_MAX_W", "1.0"))   # 1 W

# ---------------------------------------------------------------------------
# Adaptive Selection Hyperparameters
# ---------------------------------------------------------------------------
# Composite score weights (w_e + w_l + w_t should sum to 1; w_f is additive fairness)
SCORE_W_ENERGY  = float(os.getenv("SCORE_W_ENERGY",  "0.10"))  # resource/energy term
SCORE_W_LOSS    = float(os.getenv("SCORE_W_LOSS",    "0.40"))  # loss / accuracy term
SCORE_W_TIME    = float(os.getenv("SCORE_W_TIME",    "0.40"))  # latency term (normalized)
SCORE_W_FAIR    = float(os.getenv("SCORE_W_FAIR",    "0.10"))  # fairness (additive)
SCORE_W_ERROR   = float(os.getenv("SCORE_W_ERROR",   "0.20"))  # straggler boost (additive)
SCORE_W_COMPLETION = float(os.getenv("SCORE_W_COMPLETION", "0.20")) # completion boost (additive)
SCORE_W_AE      = float(os.getenv("SCORE_W_AE",      "0.20"))  # accuracy/energy efficiency ratio
STALENESS_EXP      = float(os.getenv("STALENESS_EXP",       "0.05"))   # base of (1+exp)^age; 0.1→~1.6× per 5 rounds
LOSS_DECAY_ROUNDS  = float(os.getenv("LOSS_DECAY_ROUNDS",   "15.0"))  # rounds half-life for stale loss decay

# ---------------------------------------------------------------------------
# Statistical Utility Weights  (U_stat = w_dl·ΔL + w_gn·‖g‖ + w_res·e)
# ---------------------------------------------------------------------------
SCORE_W_LOSS_DELTA = float(os.getenv("SCORE_W_LOSS_DELTA", "0.40"))  # loss-delta signal weight
SCORE_W_GRAD_NORM  = float(os.getenv("SCORE_W_GRAD_NORM",  "0.40"))  # gradient-norm signal weight
SCORE_W_RESOURCE   = float(os.getenv("SCORE_W_RESOURCE",   "0.20"))  # normalized resource readiness weight

# Warm-start prior for cold-start clients (no history yet)
WARM_START_PRIOR   = float(os.getenv("WARM_START_PRIOR",    "0.5"))   # U_stat prior for unseen clients

# Kalman filter parameters
KALMAN_R        = float(os.getenv("KALMAN_R",        "0.015")) # observation noise
KALMAN_P0       = float(os.getenv("KALMAN_P0",       "0.3"))   # initial uncertainty
RETAIN_MAX_P_RATIO = float(os.getenv("RETAIN_MAX_P_RATIO",       "0.8"))   # retention gate max P ratio
KALMAN_SHAT_DECAY = float(os.getenv("KALMAN_SHAT_DECAY",       "0.98"))   # passive score decay
Q_MIN           = float(os.getenv("Q_MIN",           "1e-4"))  # stabilize Kalman process noise

# Staleness and Fairness tunables
F_MAX           = float(os.getenv("F_MAX",           "4.0"))   # cap on fairness boost
QUALITY_THRESHOLD = float(os.getenv("QUALITY_THRESHOLD", "0.5"))   # boost gated on relative loss
IMPROVEMENT_THRESHOLD = float(os.getenv("IMPROVEMENT_THRESHOLD", "0.95")) # 5% minimum improvement

# UCB exploration parameter
UCB_BETA        = float(os.getenv("UCB_BETA",        "1.0"))

# Confidence signal parameters
CONF_W_COV      = float(os.getenv("CONF_W_COV",      "0.3"))   # coverage weight
CONF_W_PRED     = float(os.getenv("CONF_W_PRED",     "0.4"))   # prediction weight
CONF_W_RANK     = float(os.getenv("CONF_W_RANK",     "0.3"))   # rank stability weight
CONF_TAU_COV    = int(os.getenv("CONF_TAU_COV",      "3"))     # obs needed for coverage
CONF_RANK_W     = int(os.getenv("CONF_RANK_W",       "4"))     # Jaccard window size
UCB_CONF_THRESHOLD = float(os.getenv("UCB_CONF_THRESHOLD",     "0.3"))   #  confidence below which UCB/uniform mixing activates

# Error prediction History
MAX_PRED_HISTORY = int(os.getenv("MAX_PRED_HISTORY", "20"))

# K and K_min fraction of N
SELECTION_K = float(os.getenv("SELECTION_K", "0.33"))
SELECTION_K_MIN = float(os.getenv("SELECTION_K_MIN", "0.17"))

# Fixed candidate pool size used by Variant C (random baseline)
SELECTION_M_FIXED = float(os.getenv("SELECTION_M_FIXED", "0.4"))  # fraction of N

# ---------------------------------------------------------------------------
# Straggler-dropping thresholds  (Variant B — select_adaptive_m)
# ---------------------------------------------------------------------------
# Score-gap filter: drop any client whose score is more than
#   STRAGGLER_SIGMA * pool_std_dev  below the pool mean.
STRAGGLER_SIGMA         = float(os.getenv("STRAGGLER_SIGMA",         "1.5"))
# Hard absolute floor: never keep a client with score below this value.
STRAGGLER_ABS_MIN       = float(os.getenv("STRAGGLER_ABS_MIN",       "0.05"))
# Latency veto: additionally drop clients whose predicted latency exceeds
#   STRAGGLER_LATENCY_RATIO * median(T_hat) for the scored pool.
STRAGGLER_LATENCY_RATIO = float(os.getenv("STRAGGLER_LATENCY_RATIO", "2.0"))

# ---------------------------------------------------------------------------
# Split Learning Configuration
# ---------------------------------------------------------------------------
# CUT_LAYER controls the training paradigm:
#   1.0  = Traditional Federated Learning (default, full model on client)
#   0.0  = Server-side training only (benchmark mode)
#   0.5  = Adaptive SplitFed (server decides cut point per round)
#   Other = Fixed split at that fraction of layers
CUT_LAYER = float(os.getenv("CUT_LAYER", "1.0"))

# Learning rate for server-side model portion during split learning
SPLIT_SERVER_LR = float(os.getenv("SPLIT_SERVER_LR", "0.01"))

# ---------------------------------------------------------------------------
# Aggregation Strategy
# ---------------------------------------------------------------------------
AGGREGATION_STRATEGY = os.getenv("AGGREGATION_STRATEGY", "FedAvg")
FEDPROX_MU_BASE = float(os.getenv("FEDPROX_MU_BASE", "0.01"))

# FedAdam Parameters
FEDADAM_BETA1 = float(os.getenv("FEDADAM_BETA1", "0.9"))
FEDADAM_BETA2 = float(os.getenv("FEDADAM_BETA2", "0.999"))
FEDADAM_EPS = float(os.getenv("FEDADAM_EPS", "1e-8"))
SERVER_LR = float(os.getenv("SERVER_LR", "1e-2"))
USE_PROX = os.getenv("USE_PROX", "true").lower() == "true"
ALLOW_PERSISTENT_STATE = os.getenv("ALLOW_PERSISTENT_STATE", "true").lower() == "true"
FEDADAM_MOMENTUM_BUFFER_SIZE = int(os.getenv("FEDADAM_MOMENTUM_BUFFER_SIZE", "5"))

# ---------------------------------------------------------------------------
# MLflow Configuration
# ---------------------------------------------------------------------------
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow.mlflow.svc.cluster.local:5000")
MLFLOW_EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "federated-learning")
MODEL_NAME = os.getenv("MODEL_NAME", "federated_onnx_model")

# ---------------------------------------------------------------------------
# Model Configuration
# ---------------------------------------------------------------------------
INPUT_DIM = int(os.getenv("INPUT_DIM", "784"))
HIDDEN_DIM = int(os.getenv("HIDDEN_DIM", "128"))
OUTPUT_DIM = int(os.getenv("OUTPUT_DIM", "10"))

# ---------------------------------------------------------------------------
# Champion Model Thresholds
# ---------------------------------------------------------------------------
CHAMPION_ACCURACY_THRESHOLD = float(os.getenv("CHAMPION_ACCURACY_THRESHOLD", "0.85"))
CHAMPION_IMPROVEMENT_THRESHOLD = float(os.getenv("CHAMPION_IMPROVEMENT_THRESHOLD", "0.01"))

# ---------------------------------------------------------------------------
# Latency Estimation Parameters  (mirrors train.py computation model)
# ---------------------------------------------------------------------------

# Gradient upload payload (model weights in float32, ~102 K params × 4 B ≈ 0.4 MB)
GRADIENT_BYTES_MB       = float(os.getenv("GRADIENT_BYTES_MB",       "0.4"))

# Per-core CPU throughput estimate (GFLOP/s). Conservative for embedded/VM cores.
CPU_GFLOPS_PER_CORE     = float(os.getenv("CPU_GFLOPS_PER_CORE",     "1.0"))

# Per-batch CPU throttle delay (seconds) — mirrors train.py:
#   cpu_delay = CPU_DELAY_SCALE * (4.0 / available_cores)  per batch
CPU_DELAY_SCALE         = float(os.getenv("CPU_DELAY_SCALE",         "0.005"))

# Expected local training epochs and batch size used by clients
CLIENT_LOCAL_EPOCHS     = int(os.getenv("CLIENT_LOCAL_EPOCHS",       "5"))
CLIENT_BATCH_SIZE       = int(os.getenv("CLIENT_BATCH_SIZE",         "16"))

# Expected local dataset size per client
CLIENT_LOCAL_SAMPLES    = int(os.getenv("CLIENT_LOCAL_SAMPLES",      "600"))
DATASET = os.getenv("DATASET", "MNIST")

# FLOPs per training sample (forward+backward for MLP)
if DATASET in ("MNIST", "FASHION", "FASHION_MNIST"):
    MODEL_FLOPS_PER_SAMPLE = float(os.getenv("MODEL_FLOPS_PER_SAMPLE", "3e5"))
else:
    MODEL_FLOPS_PER_SAMPLE = float(os.getenv("MODEL_FLOPS_PER_SAMPLE", "1.18e6"))

# Battery thresholds — mirrors train.py γ_bat throttling
BAT_LOW_THRESHOLD       = float(os.getenv("BAT_LOW_THRESHOLD",       "0.20")) 
BAT_CRITICAL_THRESHOLD  = float(os.getenv("BAT_CRITICAL_THRESHOLD",  "0.10"))

# Memory threshold for half-batch-size reduction (mirrors train.py logic, 2 GB)
MEM_LOW_CAPACITY_BYTES  = float(os.getenv("MEM_LOW_CAPACITY_BYTES",  str(2 * 1024**3)))

# Minimum / maximum believable round latency (seconds) — safety clamp
LATENCY_MIN_S           = float(os.getenv("LATENCY_MIN_S",           "1.0"))
LATENCY_MAX_S           = float(os.getenv("LATENCY_MAX_S",           "200.0"))

# Deadline slack factor: T_deadline = DEADLINE_SLACK × T̂_(slowest selected)
DEADLINE_SLACK          = float(os.getenv("DEADLINE_SLACK",          "1.3"))
