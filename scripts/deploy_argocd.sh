#!/usr/bin/env bash
# Install Argo CD into the kind cluster and hand the app over to GitOps.
# Run after scripts/deploy_kind.sh. Uses the isolated kubeconfig.
set -euo pipefail
cd "$(dirname "$0")/.."
export KUBECONFIG="$PWD/.kube/kind-heart.yaml"

kubectl create namespace argocd --dry-run=client -o yaml | kubectl apply -f -
kubectl apply -n argocd --server-side --force-conflicts \
  -f https://raw.githubusercontent.com/argoproj/argo-cd/stable/manifests/install.yaml
kubectl -n argocd rollout status deploy/argocd-server --timeout=300s
kubectl -n argocd rollout status deploy/argocd-repo-server --timeout=300s

# Hand ownership from the Helm CLI to Argo CD (same release name -> same objects)
if helm status heart -n heart-mlops >/dev/null 2>&1; then
  helm uninstall heart -n heart-mlops
fi
kubectl apply -f argocd/
kubectl -n argocd wait application/heart-api --for=jsonpath='{.status.health.status}'=Healthy --timeout=300s

echo "Argo CD admin password:"
kubectl -n argocd get secret argocd-initial-admin-secret -o jsonpath='{.data.password}' | base64 -d; echo
echo "UI: kubectl -n argocd port-forward svc/argocd-server 8443:443  ->  https://localhost:8443 (user: admin)"
