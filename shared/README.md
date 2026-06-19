# Shared Library (`shared/`)

This directory contains common code shared across both the **Federated Learning Server** and the **Tinygrad Clients**. It ensures that both entities use the exact same data structures, protocols, and serialization methods, avoiding mismatches during communication.

## 📁 Files

### `protocol.py`
Defines the communication protocol and data serialization format between the server and the clients.
- Serializes and deserializes neural network weights into byte streams for HTTP transfer.
- Defines standard expected payload structures (e.g., `StatusRequest`, `EvaluationRequest`).
- Handles data formatting for metrics transmission.

### `dataset.py`
Provides consistent dataset loaders for both the server (for centralized ONNX evaluation) and the clients (for local training).
- Supports **MNIST**, **Fashion-MNIST**, and **CIFAR-10**.
- Automatically handles dataset downloading, caching, and parsing.
- Handles Dirichlet partitioning to simulate non-IID data distribution across federated clients.
- Used by the `dataset-prep` job to load and store dataset splits in SeaweedFS (S3) for clients to consume.
