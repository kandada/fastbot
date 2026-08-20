#!/bin/bash
set -e

policy_name=FastBot_GOAI
gpu_id=${1}
policy_conda_env=${2}
CKPT_PATH=${3:-}
PORT=${4:-6002}
DEVICE=${5:-cuda}
STATS_KEY=${6:-aloha}
DTYPE=${7:-float32}
INFERENCE_BACKEND=${8:-standard}

export CUDA_VISIBLE_DEVICES="${gpu_id}"
echo -e "\033[33m[INFO] GPU ID (to use): ${gpu_id}\033[0m"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BENCH_ROOT="$(cd "${XPL_ROOT}/.." && pwd)"
FASTBOT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
yaml_file="${XPL_ROOT}/policy/${policy_name}/deploy.yml"

# XPolicyLab parent + FastBot repo + InternVLA-A1.5 backend src
A15_SRC="${XPL_ROOT}/policy/InternVLA_A1_5/internvla_a1_5/src"
export PYTHONPATH="${BENCH_ROOT}:${FASTBOT_ROOT}:${A15_SRC}:${PYTHONPATH:-}"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${policy_conda_env}"

PYTHONWARNINGS=ignore::UserWarning \
python "${XPL_ROOT}/setup_policy_server.py" \
    --config_path "${yaml_file}" \
    --overrides \
        port="${PORT}" \
        policy_name="${policy_name}" \
        ckpt_path="${CKPT_PATH}" \
        stats_key="${STATS_KEY}" \
        dtype="${DTYPE}" \
        device="${DEVICE}" \
        inference_backend="${INFERENCE_BACKEND}"
