# FL Experiment Dashboard

A web-based configuration UI for the Federated & Split Learning Kubernetes pipeline. Edit all experiment parameters visually and deploy to your k3d cluster with a single click.

## Screenshot

```
┌─────────────────────────────────────────────────────────────────┐
│  ⚡ FL Experiment Dashboard                         [Pods] [↻]  │
├─────────────────────────────────────────────────────────────────┤
│  Cluster Pods: ● server  ● client-low-0  ● client-mid-0  ...   │
├──────────────────────┬──────────────────────────────────────────┤
│  🧪 Experiment Setup │  🎯 Client Selection                     │
│  Dataset: [FASHION▾] │  Training: [select_adaptive_m ▾]         │
│  Alpha:   [0.1     ] │  Eval:     [select_fastest    ▾]         │
│  CUT_LAYER: [1.0 ▾] │  K: [0.79]  K_min: [0.50]  M: [0.79]   │
├──────────────────────┼──────────────────────────────────────────┤
│  🧮 Aggregation      │  🏋️ Training Hyperparameters              │
│  Strategy: [FedAdam▾]│  Epochs: [5]  Batch: [16]  LR: [0.01]  │
│  FedProx:  [Off   ▾] │                                          │
├──────────────────────┴──────────────────────────────────────────┤
│  🖥️ Client Tiers                                                │
│  ┌─ Low ──┐  ┌─ Mid ──┐  ┌─ High ─┐                            │
│  │ Rep:10 │  │ Rep:10 │  │ Rep:10 │                             │
│  └────────┘  └────────┘  └────────┘                             │
├─────────────────────────────────────────────────────────────────┤
│  [💾 Save] │ [📦 Dataset Prep] [🖧 Server] [👥 Clients] │ [🚀 All]│
└─────────────────────────────────────────────────────────────────┘
```

## Prerequisites

- Python 3.10+
- `kubectl` configured and connected to your k3d cluster
- The k8s manifests in `../k8s/` (this is part of the main repository)

## Installation & Running

From the **project root**:

```bash
pip install -r dashboard/requirements.txt
python dashboard/server.py
```

Then open **http://localhost:9090** in your browser.

## What It Does

### 📖 Read

The dashboard parses the Kubernetes YAML manifests (`k8s/*.yaml`) on startup and extracts every configurable parameter — dataset, alpha, cut layer, selection strategies, aggregation, training hyperparameters, round control, scoring weights, client tier replicas, and hard veto thresholds.

### ✏️ Edit

All values are editable through the UI. Changes are highlighted in yellow. Related fields auto-sync:
- Changing **Alpha** in "Experiment Setup" also updates the Dataset Prep job's Alpha
- Changing **CUT_LAYER** also updates the client-side override

### 🚀 Deploy

Click any deploy button to:
1. **Save** the current config values back into the YAML files (preserving formatting, comments, and YAML anchors)
2. **Apply** the manifests via `kubectl apply`
3. **Restart** the relevant deployments/statefulsets

| Button | What It Does |
|--------|-------------|
| 💾 Save Config | Writes config to YAML files only (no kubectl) |
| 📦 Deploy Dataset Prep | Deletes and re-creates the dataset preparation Job |
| 🖧 Deploy Server | Applies the server ConfigMap + Deployment and triggers a rollout restart |
| 👥 Deploy Clients | Deletes and re-creates all client StatefulSets |
| 🚀 Deploy All | Runs Dataset Prep → Server → Clients in sequence |

### 📡 Pod Status

Click the **Pods** button in the header to fetch live pod status from the `mlflow` namespace. Each pod shows as a colored chip:
- 🟢 Running
- 🔵 Succeeded
- 🟡 Pending
- 🔴 Failed

## Configuration Sections

| Section | Key Parameters |
|---------|---------------|
| **Experiment Setup** | `DATASET`, `ALPHA`, `CUT_LAYER`, `EXPERIMENT_NAME` |
| **Client Selection** | `TRAINING_SELECTION_STRATEGY`, `EVAL_SELECTION_STRATEGY`, `SELECTION_K`, `SELECTION_M_FIXED` |
| **Aggregation** | `AGGREGATION_STRATEGY`, `USE_PROX`, `SERVER_LR`, `FEDADAM_EPS` |
| **Training** | `MAX_EPOCHS`, `BATCH_SIZE`, `LEARNING_RATE` |
| **Round Control** | `NUM_CLIENTS`, `TOTAL_ROUNDS`, `EVAL_ROUNDS`, timeouts |
| **Client Tiers** | Replicas per tier (low/mid/high), `CLIENT_CUT_LAYER` override |
| **Dataset Prep** | `PREP_ALPHA`, `FORCE_REGEN` |
| **Advanced** | Scoring weights, UCB/Kalman parameters, confidence metrics, hard veto thresholds |

## API Endpoints

The dashboard exposes a REST API that can also be used programmatically:

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/config` | Returns all current config values as JSON |
| `POST` | `/api/config` | Updates config values in YAML files. Body: `{"config": {"KEY": "value"}}` |
| `POST` | `/api/deploy` | Deploys a target. Body: `{"target": "server\|clients\|dataset-prep\|all"}` |
| `GET` | `/api/pods` | Returns current pod status from the mlflow namespace |

## File Structure

```
dashboard/
├── server.py          # FastAPI backend (YAML parsing, kubectl execution)
├── requirements.txt   # Python dependencies
├── README.md          # This file
└── static/
    ├── index.html     # Dashboard HTML
    ├── style.css      # Dark glassmorphism theme
    └── app.js         # Frontend logic (config sync, deploy, toasts)
```
