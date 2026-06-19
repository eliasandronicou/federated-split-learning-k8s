#!/bin/bash

# Ensure we are in the monitoring directory where the YAML files live
cd "$(dirname "$0")"

echo "🚀 Starting monitoring stack deployment..."

# Create the namespace (suppress error if it already exists)
kubectl create namespace monitoring --dry-run=client -o yaml | kubectl apply -f -

echo "📦 Adding Helm repositories..."
helm repo add prometheus-community https://prometheus-community.github.io/helm-charts
helm repo add grafana https://grafana.github.io/helm-charts
helm repo add kepler https://sustainable-computing-io.github.io/kepler-helm-chart
helm repo update

echo "⚙️ Installing Prometheus..."
helm upgrade --install prom prometheus-community/prometheus \
  --namespace monitoring \
  -f prom-values.yaml

echo "📊 Installing Grafana..."
helm upgrade --install grafana grafana/grafana \
  --namespace monitoring \
  -f grafana-values.yaml

echo "📈 Loading Grafana dashboard..."
kubectl create configmap energy-dashboard --from-file=dashboard.json=json-model.json -n monitoring --dry-run=client -o yaml | kubectl apply -f -
kubectl label configmap energy-dashboard grafana_dashboard=1 -n monitoring --overwrite

echo "⚡ Installing Kepler..."
helm upgrade --install kepler kepler/kepler \
  --namespace monitoring \
  -f kepler-values.yaml \
  --set serviceMonitor.enabled=false \
  --set image.pullPolicy=Always

echo "🔧 Patching Kepler for k3d compatibility..."
# Wait a few seconds to ensure the DaemonSet is created before patching
sleep 3

# Using a Strategic Merge Patch to target the "usr-src" volume directly by name
kubectl patch daemonset kepler -n monitoring --type=strategic -p '{
  "spec": {
    "template": {
      "spec": {
        "volumes": [
          {
            "name": "usr-src",
            "hostPath": {
              "path": "/usr/src",
              "type": "DirectoryOrCreate"
            }
          }
        ]
      }
    }
  }
}'

echo "✅ Deployment triggered! Wait a minute for the pods to spin up."
echo "➡️  Prometheus port-forward: kubectl port-forward svc/prom-prometheus-server -n monitoring 9090:80"
echo "➡️  Grafana port-forward:    kubectl port-forward svc/grafana -n monitoring 3000:80"