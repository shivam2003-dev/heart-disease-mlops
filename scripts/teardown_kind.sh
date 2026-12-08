#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
kind delete cluster --name heart-mlops --kubeconfig .kube/kind-heart.yaml
