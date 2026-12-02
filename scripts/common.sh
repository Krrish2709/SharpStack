#!/bin/bash
# Shared settings, sourced by every script. All paths are relative to the repository root.
set -euo pipefail
export ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export RIDESAFE_ROOT="$ROOT"
export YOLO_CONFIG_DIR="$ROOT/.ultralytics"
export PYTHONUNBUFFERED=1
WORKERS=${WORKERS:-8}
cd "$ROOT"
mkdir -p work results
