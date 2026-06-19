# Federated Learning Server

This directory contains the central aggregation server for the federated learning pipeline. The codebase follows a modular structure for maintainability, clarity, and extensibility.

## 📁 Architecture Overview

```
server/
├── api/                   # HTTP endpoints and routing
│   └── endpoints.py       # FastAPI handlers for client communication
├── core/                  # Core federation logic
│   ├── aggregation.py     # Gradient aggregation and FedAdam
│   ├── round_manager.py   # Round transitions, timeouts, and phase management
│   └── split_learning.py  # SplitFed training flows
├── utils/                 # Utilities and helpers
│   ├── energy.py          # Energy consumption calculations
│   ├── evaluate.py        # Centralized and federated evaluation workflows
│   ├── metrics.py         # Round metrics (loss, energy, resources)
│   ├── model_push.py      # Network utilities for pushing models to clients
│   ├── onnx_utils.py      # Serialization and deserialization
│   ├── profiles.py        # Client profiling and metric tracking
│   └── round_logging.py   # MLflow round tracking
├── mlflow_utils/          # MLflow integration and experiment tracking
├── selection/             # Client selection algorithms (Adaptive-M, Random-M, Oracle)
├── tests/                 # Unit tests (e.g., test_fedadam.py)
├── config.py              # Configuration and environment variable loader
├── main.py                # Server entry point and FastAPI initialization
└── state.py               # Global Thread-safe state management
```

## 🚀 Entry Point
The main entry point for the server is `main.py`. It initializes the MLflow tracking session, loads or initializes the global model weights, creates the global state, and spins up the FastAPI app.

```bash
# Start the server (from the server directory)
python main.py
```

## 🔄 Federation Lifecycle

1. **Initialization:** The server spins up, awaiting client registrations (`/client_status`).
2. **Selection:** `round_manager.py` queries the `selection/` subsystem to pick $M$ clients to query and $K$ clients to select.
3. **Distribution:** The global model is pushed to clients using `model_push.py`.
4. **Training (Clients):** Clients perform local updates.
5. **Collection:** Gradients are received by `api/endpoints.py` (`/aggregate_weights`).
6. **Aggregation:** Once the $K$ threshold is met or the timeout triggers, `aggregation.py` applies the updates (e.g. FedAdam) to the global model.
7. **Evaluation:** `evaluate.py` orchestrates evaluation based on pre-training accuracy or a dedicated server-side test set.

## 🔧 Thread Safety
Due to concurrent connections from hundreds of simulated clients, global state such as the current model weights, the pending gradients, and client metadata are strictly managed through `state.py` using threading locks.

## 📝 Modifying the Pipeline
If you wish to modify the server's behavior, find the appropriate module:
- **Changing optimization/aggregation:** `core/aggregation.py`
- **Modifying client APIs:** `api/endpoints.py`
- **Tuning client selection logic:** `selection/`
- **Adding new tracking metrics:** `utils/metrics.py` and `utils/round_logging.py`
