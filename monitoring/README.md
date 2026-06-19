# Kubernetes Energy Monitoring Stack

A lightweight, turn-key monitoring stack for measuring power and energy consumption of your Kubernetes workloads. This stack bundles Prometheus, Grafana, and Kepler to provide real-time insights into the energy impact of your cluster.

## Architecture

| Component | Role |
|-----------|------|
| **Prometheus** | Scrapes and stores metrics from the cluster. |
| **Grafana** | Visualizes metrics and ships with an auto-provisioned energy dashboard. |
| **Kepler** | Uses eBPF to gather node-level energy and power consumption metrics. |

All components are deployed into the `monitoring` namespace. Kepler metrics are scraped as a static Prometheus target on port `9102`. A generic Kubernetes Cluster Energy Metrics dashboard is pre-loaded into Grafana.

## Prerequisites

- A running Kubernetes cluster (e.g., k3d, minikube, EKS, GKE)
- [`helm`](https://helm.sh/docs/intro/install/) installed locally
- `kubectl` configured and connected to your cluster

## Installation

To deploy the entire monitoring stack in one go, simply run the setup script:

```bash
./run.sh
```

*(Note: The script includes a specific patch for `k3d` users to mount `/usr/src` to the Kepler daemonset. If you are not using `k3d`, this patch is harmless but you can safely remove it from `run.sh` if desired.)*

## Accessing the Dashboards

Once the pods are running, you can access the various services using port-forwarding:

| Service | Port-forward Command | Local URL |
|---------|-----------------------|-----------|
| **Grafana** | `kubectl port-forward svc/grafana -n monitoring 3000:80` | [http://localhost:3000](http://localhost:3000) |
| **Prometheus** | `kubectl port-forward svc/prom-prometheus-server -n monitoring 9090:80` | [http://localhost:9090](http://localhost:9090) |
| **Kepler** | `kubectl port-forward svc/kepler -n monitoring 9102:9102` | [http://localhost:9102/metrics](http://localhost:9102/metrics) |

**Grafana Credentials:**
- **Username:** `admin`
- **Password:** `admin`

When you log into Grafana, navigate to **Dashboards** to find the pre-loaded **Kubernetes Cluster Energy Metrics** dashboard.

## Teardown

To remove all monitoring components and delete the `monitoring` namespace, run:

```bash
./remove.sh
```

## Customization

- **Grafana Dashboard:** Edit `json-model.json` to tweak the dashboard or add new panels. The deployment script will automatically update the ConfigMap.
- **Prometheus/Kepler/Grafana Values:** Edit the respective `-values.yaml` files to customize the Helm chart deployments (e.g., change resource limits, scrape intervals, etc.).
