# Federated Learning on Kubernetes

This repository implements a **Federated Learning Simulation** built on Kubernetes (k3d). It orchestrates a central aggregation server and dynamically scaling client pods (running Tinygrad) that train neural networks collaboratively on distributed, non-IID data without sharing raw datasets.

## 🏗 Architecture Overview

| Component | Tech Stack | Role |
|-----------|------------|------|
| **Orchestrator** | Kubernetes (k3d) | Manages container lifecycle (Server, Clients, Sidecars) |
| **Tracker** | MLflow | Tracks model metrics, losses, latencies, and energy |
| **Communication** | FastAPI / HTTP | Transmits model weights and gradients between server and clients |
| **Server** | Python (ONNX) | Aggregates gradients (FedAdam/FedAvg), tracks latency, predicts dropouts |
| **Clients** | Tinygrad | Trains local models on partitioned data chunks |
| **Storage** | SeaweedFS (S3) | Distributed artifact storage for MLflow and datasets |
| **Database** | PostgreSQL | MLflow backend store |

---

## 🚀 Commands Reference

Below are the most common commands used to build, update, and manage the federated learning pipeline.

### 1. Build and Import Docker Images

Whenever you update the code, rebuild the corresponding container image and import it into the local k3d cluster (`mlops-cluster`).

**Data Preparation Job:**
```bash
docker build -t fl-dataset-prep:latest -f dataset_prep/Dockerfile .
k3d image import fl-dataset-prep:latest -c mlops-cluster
```

**Metrics Sidecar (Client Simulation):**
```bash
docker build -t fl-metrics-sidecar:latest -f sidecar/Dockerfile .
k3d image import fl-metrics-sidecar:latest -c mlops-cluster
```

**Aggregation Server:**
```bash
docker build -t fl-server:latest -f server/Dockerfile .
k3d image import fl-server:latest -c mlops-cluster
```

**Tinygrad Client:**
```bash
docker build -t fl-client-tinygrad:latest -f client/tinygrad/Dockerfile .
k3d image import fl-client-tinygrad:latest -c mlops-cluster
```

---

### 2. Deploy and Run the Pipeline

**Prepare Data (Runs once before training):**
Generates dataset partitions and uploads them to SeaweedFS.
```bash
kubectl delete job dataset-prep -n mlflow
kubectl apply -f k8s/dataset-prep-job.yaml -n mlflow
kubectl logs -n mlflow -l app=dataset-prep --tail=50 -f
```

**Deploy / Restart the Aggregation Server:**
```bash
kubectl apply -f k8s/server-deployment.yaml
kubectl rollout restart deployment/federated-server -n mlflow
```

**Deploy / Restart Clients:**
Clients are deployed as a StatefulSet to maintain identity and sticky sidecar configurations.
```bash
kubectl apply -f k8s/clients-stateful.yaml

# To wipe and recreate clients from scratch:
kubectl delete -f k8s/clients-stateful.yaml
kubectl apply -f k8s/clients-stateful.yaml
```

---

## 📊 Monitoring

**MLflow Dashboard:**
```bash
kubectl port-forward svc/mlflow -n mlflow 5000:5000
```
Then navigate to [http://localhost:5000](http://localhost:5000) to view active training runs, metrics, and generated HTML artifact reports.

**Logs:**
```bash
# Server Logs
kubectl logs -n mlflow deployment/federated-server -f

# Client Logs (e.g. client 0)
kubectl logs -n mlflow federated-client-0 -c tinygrad-client -f
```
