#!/usr/bin/env bash
# One-shot local deployment on kind (Kubernetes-in-Docker).
# Uses an ISOLATED kubeconfig (.kube/kind-heart.yaml) so your default kube context is untouched.
set -euo pipefail
cd "$(dirname "$0")/.."

CLUSTER=heart-mlops
export KUBECONFIG="$PWD/.kube/kind-heart.yaml"
IMAGE=ghcr.io/shivam2003-dev/heart-disease-api:1.0.0
mkdir -p .kube

if ! kind get clusters | grep -qx "$CLUSTER"; then
  kind create cluster --name "$CLUSTER" --config k8s/kind-config.yaml --kubeconfig "$KUBECONFIG"
fi

echo "==> ingress-nginx"
kubectl apply -f https://raw.githubusercontent.com/kubernetes/ingress-nginx/controller-v1.12.0/deploy/static/provider/kind/deploy.yaml
kubectl -n ingress-nginx rollout status deploy/ingress-nginx-controller --timeout=180s

echo "==> metrics-server (for HPA)"
kubectl apply -f https://github.com/kubernetes-sigs/metrics-server/releases/download/v0.7.2/components.yaml
kubectl -n kube-system patch deploy metrics-server --type=json \
  -p='[{"op":"add","path":"/spec/template/spec/containers/0/args/-","value":"--kubelet-insecure-tls"}]' || true

echo "==> build + load image"
docker build -t "$IMAGE" .
kind load docker-image "$IMAGE" --name "$CLUSTER"

echo "==> helm upgrade --install"
kubectl create namespace heart-mlops --dry-run=client -o yaml | kubectl apply -f -
helm upgrade --install heart helm/heart-disease-api -n heart-mlops --wait --timeout 180s

echo "==> monitoring (Prometheus + Grafana)"
kubectl apply -f k8s/monitoring/prometheus.yaml
kubectl -n monitoring create configmap grafana-dashboards \
  --from-file=monitoring/grafana/dashboards/heart-api.json --dry-run=client -o yaml | kubectl apply -f -
kubectl apply -f k8s/monitoring/grafana.yaml
kubectl -n monitoring rollout status deploy/prometheus --timeout=180s
kubectl -n monitoring rollout status deploy/grafana --timeout=180s

kubectl get pods,svc,ingress,hpa -n heart-mlops
cat <<MSG

API (via Ingress):  http://localhost:8088/docs
Predict:            curl -X POST localhost:8088/predict -H 'content-type: application/json' -d @sample_input.json
Prometheus:         http://localhost:9093
Grafana:            http://localhost:3030   (anonymous viewer, admin/admin)
kubectl:            export KUBECONFIG=$KUBECONFIG
MSG
