"""
Canonical metric schema for the federated learning MLflow logging system.

This is the single source of truth for all metric names, rename mappings,
and per-client key patterns. Every logger and auditor imports from here.
"""

# ---------------------------------------------------------------------------
# Canonical metric registry
# ---------------------------------------------------------------------------
# "canonical/key": ("per_round"|"aggregate"|"per_client_artifact", "description")

CANONICAL_METRICS: dict[str, tuple[str, str]] = {
    # MODEL QUALITY
    "model/test_acc":                   ("aggregate",  "Test accuracy on held-out global set"),
    "model/global_loss":                ("aggregate",  "Global objective F(theta)"),
    "model/local_acc_selected":         ("per_round",  "Mean local accuracy of selected clients"),
    "model/local_loss_selected":        ("per_round",  "Mean local loss of selected clients"),

    # ENERGY (Cumulative tracking)
    "energy/server_E_total_cumulative": ("per_round",  "Running sum of server_E_total"),
    "energy/client_E_total_cumulative": ("per_round",  "Running sum of client_E_total"),
    "energy/server_E_train_cumulative": ("per_round",  "Running sum of server_E_train"),
    "energy/client_E_train_cumulative": ("per_round",  "Running sum of client_E_train"),
    "energy/server_E_comm_cumulative":  ("per_round",  "Running sum of server_E_comm"),
    "energy/client_E_comm_cumulative":  ("per_round",  "Running sum of client_E_comm"),
    "energy/E_train_cumulative":        ("per_round",  "Running sum of E_train"),
    "energy/E_comm_cumulative":         ("per_round",  "Running sum of E_comm"),

    # LATENCY
    "latency/T_round_wall":             ("per_round",  "Real elapsed seconds (perf_counter)"),
    "latency/T_round_simulated":        ("per_round",  "Simulated T_(K) in device-seconds"),
    "latency/T_cumulative_wall":        ("per_round",  "Running sum of T_round_wall"),
    "latency/T_cumulative_simulated":   ("per_round",  "Running sum of T_round_simulated"),

    # CLIENTS
    "clients/n_queried":                ("per_round",  "Clients sent a status request = M_t"),
    "clients/n_stragglers":             ("per_round",  "Selected clients that missed T_deadline"),
    "clients/K_targeted":               ("per_round",  "Intended selected client count = K"),
    "clients/K_actual":                 ("per_round",  "Clients whose gradient was accepted"),
}


# ---------------------------------------------------------------------------
# Energy defaults (used when computing E_query / E_radio)
# ---------------------------------------------------------------------------

E_MSG_J:        float = 0.001    # joules per status-request message
E_STATUS_TX_J:  float = 0.001   # joules per status transmission
E_RADIO_WAKE_J: float = 0.010   # joules per radio wake event
