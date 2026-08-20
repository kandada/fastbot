#!/usr/bin/env bash
# FastBot_GOAI: install FastMind + FastBot + XPolicyLab + InternVLA-A1.5 backend.
set -euo pipefail

POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FASTBOT_ROOT="$(cd "${POLICY_DIR}/.." && pwd)"          # fastbot repo root
REPO_ROOT="$(cd "${POLICY_DIR}/../.." && pwd)"           # parent workspace (RoboDojo)
CONDA_ENV="${FASTBOT_CONDA_ENV:-fastbot_goai}"

source "$(conda info --base)/etc/profile.d/conda.sh"

if [[ "${FASTBOT_SKIP_CONDA_CREATE:-0}" != "1" ]]; then
    if ! conda env list | awk '{print $1}' | grep -qx "${CONDA_ENV}"; then
        conda create -n "${CONDA_ENV}" python=3.11 -y
    fi
fi

conda activate "${CONDA_ENV}"

python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install transformers==5.2.0
python -m pip install openai

# FastMind 双环架构框架（0.2.6）
python -m pip install fastmind>=0.2.6

# FastBot（本策略宿主）
python -m pip install -e "${FASTBOT_ROOT}"

# InternVLA-A1.5 快环后端
A15_DIR="${REPO_ROOT}/XPolicyLab/policy/InternVLA_A1_5"
if [[ -d "${A15_DIR}/internvla_a1_5" ]]; then
    python -m pip install -e "${A15_DIR}/internvla_a1_5"
    TRANSFORMERS_DIR="$(python -c 'from pathlib import Path; import transformers; print(Path(transformers.__file__).parent)')"
    cp -r "${A15_DIR}/internvla_a1_5/src/lerobot/policies/pi0/transformers_replace/models" "${TRANSFORMERS_DIR}"
    cp -r "${A15_DIR}/internvla_a1_5/src/lerobot/policies/pi05/transformers_replace/models" "${TRANSFORMERS_DIR}"
    cp -r "${A15_DIR}/internvla_a1_5/src/lerobot/policies/internvla_a1_5/transformers_replace/models" "${TRANSFORMERS_DIR}"
fi

# XPolicyLab（评测接口）
if [[ -d "${REPO_ROOT}/XPolicyLab" ]]; then
    python -m pip install -e "${REPO_ROOT}/XPolicyLab"
fi

echo "[FastBot_GOAI] Done. conda activate ${CONDA_ENV}"
echo "[FastBot_GOAI] Set env: LLM_API_KEY / LLM_API_URL / LLM_MODEL_NAME (DeepSeek slow loop)"
echo "[FastBot_GOAI]           INTERNVLA_CKPT_PATH / INTERNVLA_VLM_PATH (InternVLA-A1.5 fast loop)"
