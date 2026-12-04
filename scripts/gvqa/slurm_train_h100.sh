#!/bin/bash
#SBATCH --job-name=qwen25vl-gvqa-h100
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=24:00:00
#SBATCH --output=logs/slurm_gvqa_h100_%j.out
#SBATCH --error=logs/slurm_gvqa_h100_%j.err

set -euo pipefail

# Config padrão (sobrescreva com: CONFIG=configs/gvqa/train_qwen25vl_32b_h100.yaml sbatch scripts/gvqa/slurm_train_h100.sh)
CONFIG="${CONFIG:-configs/gvqa/train_qwen25vl_7b_h100.yaml}"
NUM_GPUS="${NUM_GPUS:-8}"
DATASET_DIR="${DATASET_DIR:-}"
OUTPUT_DIR="${OUTPUT_DIR:-}"

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-0}"
export HF_HOME="${HF_HOME:-/media/ssd2/lucas.ocunha/.cache/huggingface}"
export PYTHONPATH="${PWD}/src:${PYTHONPATH:-}"

mkdir -p logs

EXTRA_ARGS=()
[[ -n "${DATASET_DIR}" ]] && EXTRA_ARGS+=(--dataset-dir "${DATASET_DIR}")
[[ -n "${OUTPUT_DIR}" ]] && EXTRA_ARGS+=(--output-dir "${OUTPUT_DIR}")

echo "=== Qwen2.5-VL GVQA Training (${NUM_GPUS}x H100) ==="
echo "Config: ${CONFIG}"

torchrun \
  --nproc_per_node="${NUM_GPUS}" \
  --master_port="${MASTER_PORT:-29517}" \
  scripts/gvqa/train.py \
  --config "${CONFIG}" \
  "${EXTRA_ARGS[@]}"
