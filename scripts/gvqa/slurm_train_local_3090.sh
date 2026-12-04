#!/bin/bash
#SBATCH --job-name=qwen25vl-gvqa-smoke
#SBATCH --partition=dev
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=28G
#SBATCH --time=06:00:00
#SBATCH --output=logs/slurm_gvqa_smoke_%j.out
#SBATCH --error=logs/slurm_gvqa_smoke_%j.err

set -euo pipefail

cd /home/lucas.ocunha/masters
mkdir -p logs

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export HF_HOME="${HF_HOME:-/media/ssd2/lucas.ocunha/.cache/huggingface}"
export PYTHONPATH="${PWD}/src:${PYTHONPATH:-}"

CONFIG="${CONFIG:-configs/gvqa/train_qwen25vl_7b_local_3090.yaml}"
MAX_STEPS="${MAX_STEPS:-}"   # ex.: MAX_STEPS=5 sbatch scripts/gvqa/slurm_train_local_3090.sh

EXTRA_ARGS=()
[[ -n "${MAX_STEPS}" ]] && EXTRA_ARGS+=(--max-steps "${MAX_STEPS}")

echo "=== Smoke Test Local Qwen2.5-VL-7B QLoRA (RTX 3090) ==="
uv run python scripts/gvqa/train.py --config "${CONFIG}" "${EXTRA_ARGS[@]}"
