# Tinygrad Federated Learning Client

This directory contains the tinygrad-based federated learning client. The client is responsible for downloading its assigned data split, receiving the global model from the server, performing local training steps, and uploading the resulting gradients back to the server.

It is built with a highly modular architecture using FastAPI for endpoints and Tinygrad for deep learning operations.

## 📁 File Structure

```text
client/tinygrad/
├── config.py              # Configuration and environment variables (Thresholds, hyperparameters)
├── client_state.py        # Thread-safe global state management (Model, Data, Status)
├── status.py              # Resource monitoring (Battery, Memory, CPU delays)
├── training.py            # Core Tinygrad training and evaluation logic (FedAvg / FedProx)
├── communication.py       # Server API utilities (uploading gradients/metrics)
├── endpoints.py           # FastAPI webhook endpoints (`/receive_model`, `/health`)
├── main.py                # Main entry point: initializes state, loads data, and boots FastAPI
└── Dockerfile             # Container definition for the client pod
```

## 🚀 Workflow

When a client pod boots up via `main.py`:
1. It downloads its allocated local dataset (MNIST, FASHION, or CIFAR-10).
2. It initializes the empty Tinygrad model structure.
3. It sends a startup status heartbeat to the aggregator server.
4. It launches a FastAPI web server, listening for instructions.

During a federated round:
1. The server pushes the latest global weights to `/receive_model`.
2. The endpoint triggers `training.py` to train on the local data using Tinygrad.
3. Once complete, `communication.py` compresses the calculated gradients and posts them back to the server.

## 🛠 Features

- **FedProx Support:** Can inject a proximal term during training to constrain drift.
- **Resource Simulation:** Hooks into the sidecar to simulate memory, network, and CPU throttling.
- **Dynamic Rejection:** Will reject training requests if simulated battery or memory crosses critical thresholds.
