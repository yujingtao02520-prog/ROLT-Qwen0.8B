#!/usr/bin/env bash
# Launch RoLT Qwen3.5-0.8B LIBERO training with full telemetry on a single RTX 5090.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ "${1:-}" == 3000 ]]; then shift; fi
ENVS="${ENVS:-envs}"
PY="${PY:-$ENVS/train/bin/python}"
HF="${HF:-$ENVS/train/bin/hf}"

if [ ! -x "$PY" ]; then
  PY="$(command -v python3 || command -v python)"
fi

if [ ! -f "data/libero/.complete" ]; then
  echo "[rolt-0.8b] Downloading physical-intelligence/libero dataset..."
  if [ -x "$HF" ]; then
    "$HF" download physical-intelligence/libero --repo-type dataset --local-dir data/libero
  else
    huggingface-cli download physical-intelligence/libero --repo-type dataset --local-dir data/libero
  fi
  touch data/libero/.complete
fi

CFG=configs/libero_0.8b_3000steps.yaml
echo "[rolt-0.8b] Starting monitored training with $CFG"
"$PY" scripts/train_libero_monitored.py --config "$CFG" "$@"
