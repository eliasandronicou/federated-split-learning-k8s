#!/bin/bash

echo "🗑️  Tearing down the monitoring stack..."

# Uninstall Helm releases (ignoring errors if they don't exist)
helm uninstall prom -n monitoring 2>/dev/null
helm uninstall grafana -n monitoring 2>/dev/null
helm uninstall kepler -n monitoring 2>/dev/null

echo "🧹 Deleting the monitoring namespace (this might take a minute)..."
kubectl delete namespace monitoring

echo "✅ Monitoring stack removed completely!"