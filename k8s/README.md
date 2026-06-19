# Kubernetes Manifests

This directory contains all Kubernetes manifests needed to deploy and run the **Federated / Split Learning** simulation on a local **k3d** cluster. Datasets (MNIST, Fashion-MNIST, CIFAR-10) are stored in **SeaweedFS** (S3-compatible), and all experiment metrics are tracked in **MLflow**.

> The main experiment goal is to **compare different client selection strategies** under both **Federated Learning** (`CUT_LAYER: "1.0"`) and **SplitFed Learning** (`CUT_LAYER: "0.5"`) across multiple datasets and non-IID levels, with results logged to MLflow.

---

## 📄 Manifest Overview

| File | Purpose |
|------|---------|
| `mlflow-stack.yaml` | Infrastructure layer — SeaweedFS (S3), PostgreSQL, MLflow server, and S3 bucket init job |
| `dataset-prep-job.yaml` | One-shot Job that downloads the chosen dataset, applies Dirichlet partitioning, and uploads splits to S3 |
| `server-deployment.yaml` | Aggregation server ConfigMap + Deployment — the **central configuration hub** for all experiment knobs |
| `clients-stateful.yaml` | Client StatefulSets (low / mid / high tiers) with metrics sidecars |

---

## ⚙️ Configuration Reference

All shared configuration lives in the `fl-global-config` ConfigMap defined in `server-deployment.yaml`. Both the server deployment and every client pod consume this ConfigMap via `envFrom`. Client-specific overrides (e.g. `CUT_LAYER`, `MAX_SAMPLES`, `P_COMP_W`) can be set per-StatefulSet in `clients-stateful.yaml`.

---

### 📊 Dataset & Data Distribution (`server-deployment.yaml` + `dataset-prep-job.yaml`)

| Variable | File | Default | Description |
|----------|------|---------|-------------|
| `DATASET` | `server-deployment.yaml` | `FASHION` | Which dataset to use. Accepted values: **`MNIST`**, **`FASHION`** (Fashion-MNIST), **`CIFAR-10`**. Must match the splits uploaded by the dataset-prep job. |
| `ALPHA` | Both | `0.1` | **Dirichlet concentration parameter** controlling non-IID degree. Lower values produce more heterogeneous (non-IID) data distributions across clients. Typical values: `0.1` (highly non-IID), `0.5` (moderately non-IID), `1.0` (near IID). **Must be set consistently** in both `server-deployment.yaml` and `dataset-prep-job.yaml`. |
| `FORCE_REGEN` | `dataset-prep-job.yaml` | `true` | When `true`, the dataset-prep job purges any existing S3 splits and regenerates them. Set to `false` to reuse existing splits for the same `ALPHA` value. |

> **To change the dataset or non-IID level:** update `DATASET` and `ALPHA` in `server-deployment.yaml` (ConfigMap), update `ALPHA` in `dataset-prep-job.yaml`, then re-run the prep job before starting training.

---

### 🔪 Federated vs. SplitFed Learning (`CUT_LAYER`)

| Variable | File | Default | Description |
|----------|------|---------|-------------|
| `CUT_LAYER` | `server-deployment.yaml` (global) / `clients-stateful.yaml` (per-client override) | `1.0` | **Controls the split point** of the model between client and server. |

| Value | Mode | Meaning |
|-------|------|---------|
| `1.0` | **Full Federated Learning (FL)** | The entire model trains on the client. The client sends full gradients to the server for aggregation. |
| `0.5` | **SplitFed Learning** | The model is split roughly in half. The client trains the bottom half and sends intermediate activations / gradients to the server, which completes forward/backward through the top half. |

> **MLflow comparison:** Run one experiment with `CUT_LAYER: "1.0"` and another with `CUT_LAYER: "0.5"` (keeping all other variables identical) to compare FL vs. SplitFed under the same selection strategy and data distribution.

---

### 🎯 Client Selection Strategies (`server-deployment.yaml`)

| Variable | Default | Description |
|----------|---------|-------------|
| `TRAINING_SELECTION_STRATEGY` | `select_fastest` | Selection algorithm used during **training** rounds. |
| `EVAL_SELECTION_STRATEGY` | `select_fastest` | Selection algorithm used during **evaluation** rounds. |

#### Available Strategies

| Strategy Name | Category | Description |
|---------------|----------|-------------|
| `select_all` | Basic | Selects every registered client. No filtering. |
| `select_odd_even` | Basic | Alternates between odd- and even-indexed clients each round. |
| `select_fastest` | Basic | Selects the top 50% of clients ranked by lowest training time. |
| `select_highest_loss` | Basic | Selects the top 50% of clients ranked by highest loss (prioritizes struggling clients). |
| `select_lowest_energy` | Basic | Selects the top 50% of clients ranked by lowest energy consumption. |
| `select_oracle` | Research (Variant A) | **Oracle upper-bound.** Queries all $N$ clients, computes precise composite scores, and selects optimal top-$K$. Unscalable but establishes a ceiling. |
| `select_adaptive_m` | Research (Variant B) | **Proposed algorithm.** Dynamically tunes query pool size $M$ using system confidence, Kalman filtering, UCB exploration, and straggler detection. |
| `select_random_m` | Research (Variant C) | **Random lower-bound.** Queries a fixed random fraction of clients and selects top-$K$ from that pool. |
| `select_random_adaptive_m` | Research (Variant D) | **Random + straggler filter hybrid.** Queries randomly like Variant C, then applies Adaptive-M's straggler-dropping logic. |

---

### 🧮 Aggregation & Optimization (`server-deployment.yaml`)

| Variable | Default | Description |
|----------|---------|-------------|
| `AGGREGATION_STRATEGY` | `FedAdam` | Gradient aggregation algorithm. Accepted values: **`FedAvg`**, **`FedAdam`**. |
| `SERVER_LR` | `0.05` | Server-side learning rate (used by FedAdam). |
| `FEDADAM_EPS` | `1e-3` | Epsilon term for FedAdam's adaptive denominator. |
| `USE_PROX` | `False` | When `True`, enables the **FedProx** proximal regularization term on clients to limit model drift. |

---

### 🏋️ Client Training Hyperparameters (`server-deployment.yaml`)

| Variable | Default | Description |
|----------|---------|-------------|
| `MAX_EPOCHS` | `5` | Number of local training epochs each client runs per round. |
| `BATCH_SIZE` | `16` | Local training batch size. |
| `LEARNING_RATE` | `0.01` | Client-side (local) SGD learning rate. |
| `STARTUP_DELAY` | `50` | Artificial startup delay (seconds) to stagger client readiness. |

---

### 🔄 Server Round Control (`server-deployment.yaml`)

| Variable | Default | Description |
|----------|---------|-------------|
| `NUM_CLIENTS` | `30` | Total expected number of clients (must match sum of StatefulSet replicas). |
| `TOTAL_ROUNDS` | `51` | Total number of federated rounds to run before the server terminates. |
| `EVAL_ROUNDS` | `10` | Evaluate the global model every N rounds. |
| `AGGREGATION_TIMEOUT` | `200` | Max seconds to wait for client gradients before aggregating with whatever is available. |
| `STARTUP_TIMEOUT_S` | `40` | Seconds to wait for client pods to register before starting round 1. |
| `MAX_STATUS_TIMEOUT` | `20` | Max seconds to wait for client status heartbeats. |
| `MIN_STATUS_TIMEOUT` | `10` | Min seconds to wait for client status heartbeats. |
| `MIN_ROUND_DURATION_S` | `20` | Minimum round duration (prevents rounds from completing too quickly). |

---

### 📐 Scoring & Selection Tuning (`server-deployment.yaml`)

These parameters fine-tune the composite scoring engine used by the research selection strategies (Adaptive-M, Oracle, etc.).

#### Statistical Utility Weights

$U_{stat} = w_{dl} \cdot \Delta L_{norm} + w_{gn} \cdot \|g\|_{norm} + w_{res} \cdot e_{norm}$

| Variable | Default | Description |
|----------|---------|-------------|
| `SCORE_W_LOSS_DELTA` | `0.40` | Weight for normalized loss improvement. |
| `SCORE_W_GRAD_NORM` | `0.40` | Weight for normalized gradient magnitude. |
| `SCORE_W_RESOURCE` | `0.20` | Weight for normalized resource availability. |
| `WARM_START_PRIOR` | `0.5` | Prior score assigned to cold-start clients with no history. |

#### UCB Exploration

| Variable | Default | Description |
|----------|---------|-------------|
| `UCB_BETA` | `1.0` | Exploration coefficient for UCB sampling ($\beta \cdot \sqrt{\ln t / N_i}$). Higher values encourage exploring less-queried clients. |

#### Kalman Filter

| Variable | Default | Description |
|----------|---------|-------------|
| `KALMAN_R` | `0.015` | Measurement noise covariance. |
| `KALMAN_P0` | `0.3` | Initial uncertainty for new clients. |

#### Confidence Metrics

| Variable | Default | Description |
|----------|---------|-------------|
| `CONF_W_COV` | `0.3` | Weight of coverage confidence (fraction of clients queried recently). |
| `CONF_W_PRED` | `0.4` | Weight of prediction confidence (Kalman filter accuracy). |
| `CONF_W_RANK` | `0.3` | Weight of rank stability confidence. |
| `CONF_TAU_COV` | `10` | Coverage window (rounds since last query). |
| `CONF_RANK_W` | `4` | Rank stability window size. |
| `UCB_CONF_THRESHOLD` | `0.3` | Confidence threshold below which more exploration is triggered. |

#### Pool Sizing

| Variable | Default | Description |
|----------|---------|-------------|
| `SELECTION_M_FIXED` | `0.79` | Fixed query fraction used by Random-M baselines ($M = \lfloor M_{fixed} \cdot N \rfloor$). |
| `SELECTION_K` | `0.79` | Target selection ratio ($K = \lfloor K \cdot N \rfloor$). |
| `SELECTION_K_MIN` | `0.50` | Minimum selection ratio after straggler dropping. |

#### Legacy Score Weights

| Variable | Default | Description |
|----------|---------|-------------|
| `SCORE_W_ENERGY` | `0.1` | Energy weight in the composite score. |
| `SCORE_W_LOSS` | `0.45` | Loss weight in the composite score. |
| `SCORE_W_TIME` | `0.45` | Time weight in the composite score. |
| `SCORE_W_FAIR` | `0.3` | Fairness weight. |
| `STALENESS_EXP` | `0.05` | Staleness exponential decay factor. |
| `SCORE_ALPHA` | `0.5` | EMA smoothing factor for scores. |
| `SCORE_W_AE` | `0.20` | Autoencoder anomaly score weight. |

---

### 🛡️ Hard Veto Thresholds (`server-deployment.yaml`)

Clients failing any of these constraints are immediately excluded from selection, regardless of their score.

| Variable | Default | Description |
|----------|---------|-------------|
| `BAT_MIN` | `0.15` | Minimum battery level (15%). |
| `BW_MIN_MBPS` | `1.0` | Minimum bandwidth in Mbps. |
| `P_TX_MIN_W` | `0.01` | Minimum transmission power (watts). |
| `P_TX_MAX_W` | `1.0` | Maximum transmission power (watts). |
| `MIN_CPU_FREE_PCT` | `0.00` | Minimum free CPU percentage (per-client, set in `clients-stateful.yaml`). |
| `MIN_MEM_FREE_PCT` | `0.0` | Minimum free memory percentage (per-client, set in `clients-stateful.yaml`). |
| `MIN_BATTERY_LEVEL` | `0.10` | Minimum battery level for client-side self-rejection. |

---

### 🖥️ Client Tiers (`clients-stateful.yaml`)

Clients are deployed as three StatefulSets simulating heterogeneous device capabilities.

| Tier | StatefulSet | Replicas | `max-samples` | `p-comp-w` | Description |
|------|-------------|----------|---------------|------------|-------------|
| **Low** | `client-low` | 10 | 1000 | 2.0 W | Weak devices — small datasets, low compute power |
| **Mid** | `client-mid` | 10 | 2000 | 5.0 W | Average devices — moderate datasets and compute |
| **High** | `client-high` | 10 | 4000 | 10.0 W | Powerful devices — large datasets, high compute |

| Annotation / Env | Description |
|-------------------|-------------|
| `max-samples` | Maximum training samples the client loads from its partition. |
| `p-comp-w` | Simulated computation power in watts (used for energy and latency modeling). |
| `tier` (label) | Device tier label (`low` / `mid` / `high`) consumed by the metrics sidecar. |

Each client pod runs two containers:
1. **`tinygrad-client`** — The FL client performing local training with Tinygrad.
2. **`metrics-sidecar`** — Simulates device resource metrics (battery, CPU, memory) written to a shared `emptyDir` volume.

---

### 📡 MLflow & Tracking (`server-deployment.yaml`)

| Variable | Default | Description |
|----------|---------|-------------|
| `MLFLOW_TRACKING_URI` | `http://mlflow.mlflow.svc.cluster.local:5000` | MLflow server endpoint. |
| `MLFLOW_S3_ENDPOINT_URL` | `http://seaweedfs.mlflow.svc.cluster.local:8333` | S3 endpoint for MLflow artifact storage. |
| `MODEL_NAME` | `federated_onnx_model` | Name of the registered ONNX model in MLflow. |
| `EXPERIMENT_NAME` | `Federated_Learning_Benchmarks` | MLflow experiment name grouping all runs. |

---

### 🏗️ Infrastructure (`mlflow-stack.yaml`)

| Component | Image | Purpose |
|-----------|-------|---------|
| **SeaweedFS** | `chrislusf/seaweedfs:4.12_full` | S3-compatible object store for datasets and MLflow artifacts. 10 Gi PVC. |
| **PostgreSQL** | `postgres:13` | Backend store for MLflow metadata. 5 Gi PVC. |
| **MLflow** | `ghcr.io/mlflow/mlflow:v2.9.2` | Experiment tracking server with S3 artifact root. |
| **S3 Init Job** | `python:3.11-slim` | Creates the `mlops-bucket` in SeaweedFS on first deploy. |

Credentials are stored in the `mlflow-secrets` Secret (default: `test` / `test` for S3, `mlflow` / `mlflow123` for Postgres).

---

## 🚀 Deployment Workflow

### 1. Create the k3d cluster

```bash
k3d cluster create mlops-cluster --agents 1 --servers 1 --port "8080:80@loadbalancer"
```

### 2. Deploy infrastructure

```bash
kubectl apply -f k8s/mlflow-stack.yaml
kubectl get pods -n mlflow -w   # wait for all pods to become Ready
```

### 3. Prepare dataset splits

Edit `ALPHA` in `dataset-prep-job.yaml` and `DATASET` / `ALPHA` in `server-deployment.yaml`, then:

```bash
kubectl delete job dataset-prep -n mlflow --ignore-not-found
kubectl apply -f k8s/dataset-prep-job.yaml -n mlflow
kubectl logs -n mlflow -l app=dataset-prep --tail=50 -f
```

### 4. Deploy the server

```bash
kubectl apply -f k8s/server-deployment.yaml
kubectl rollout restart deployment/federated-server -n mlflow
```

### 5. Deploy the clients

```bash
kubectl apply -f k8s/clients-stateful.yaml
```

### 6. Monitor via MLflow

```bash
kubectl port-forward svc/mlflow -n mlflow 5000:5000
# Open http://localhost:5000
```

---

## 🔬 Running Comparison Experiments

To compare **FL vs. SplitFed** with **different selection strategies** across datasets:

1. **Set `DATASET`** to `MNIST`, `FASHION`, or `CIFAR-10` in the ConfigMap.
2. **Set `ALPHA`** to control non-IID level (e.g. `0.1`, `0.5`, `1.0`).
3. **Set `CUT_LAYER`** to `1.0` (FL) or `0.5` (SplitFed).
4. **Set `TRAINING_SELECTION_STRATEGY`** to the desired algorithm (e.g. `select_adaptive_m`, `select_oracle`, `select_random_m`, `select_fastest`).
5. Re-apply the ConfigMap, restart server and clients, and let the run complete.
6. Repeat with different `CUT_LAYER` / strategy combinations.
7. Compare all runs side-by-side in the MLflow dashboard under the `Federated_Learning_Benchmarks` experiment.

---

## 🧹 Cleanup

```bash
# Stop training
kubectl delete -f k8s/clients-stateful.yaml
kubectl delete deployment federated-server -n mlflow

# Delete everything including data
k3d cluster delete mlops-cluster
```
