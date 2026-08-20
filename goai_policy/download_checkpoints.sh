#!/usr/bin/env bash
# Download GOAI 2026 evaluation checkpoints from ModelScope (mainland China accessible).
# Usage:
#   bash download_checkpoints.sh [target_dir]
# Default target_dir: ./checkpoints
set -euo pipefail

TARGET_DIR="${1:-./checkpoints}"
mkdir -p "${TARGET_DIR}"

echo "==> Downloading InternVLA-A1.5-RoboTwin (5.4GB) to ${TARGET_DIR}/internvla_a15_robotwin"
modelscope download --model InternRobotics/InternVLA-A1.5-RoboTwin \
  --local_dir "${TARGET_DIR}/internvla_a15_robotwin"

echo "==> Downloading Qwen3.5-2B VLM backbone (4.5GB) to ${TARGET_DIR}/Qwen3.5-2B"
modelscope download --model Qwen/Qwen3.5-2B \
  --local_dir "${TARGET_DIR}/Qwen3.5-2B"

echo "==> Verifying checksums"
EXPECTED_CKPT="ffe390760bdf63566705bc877170603396591b17ad7cb46af126ace0177a1a33"
EXPECTED_QWEN="aa33250c4fc64891ddfaba3a314fd9542ea371843c387178b425fbcc5ed680b1"

ACTUAL_CKPT=$(sha256sum "${TARGET_DIR}/internvla_a15_robotwin/model.safetensors" | awk '{print $1}')
ACTUAL_QWEN=$(sha256sum "${TARGET_DIR}/Qwen3.5-2B/model.safetensors-00001-of-00001.safetensors" | awk '{print $1}')

[[ "${ACTUAL_CKPT}" == "${EXPECTED_CKPT}" ]] && echo "OK  internvla_a15_robotwin  (SHA-256 match)" \
    || { echo "FAIL  InternVLA checkpoint SHA-256 mismatch: ${ACTUAL_CKPT}"; exit 1; }
[[ "${ACTUAL_QWEN}" == "${EXPECTED_QWEN}" ]] && echo "OK  Qwen3.5-2B  (SHA-256 match)" \
    || { echo "FAIL  Qwen3.5-2B SHA-256 mismatch: ${ACTUAL_QWEN}"; exit 1; }

echo "==> All checkpoints downloaded and verified."
