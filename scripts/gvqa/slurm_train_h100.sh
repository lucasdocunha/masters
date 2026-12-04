#!/bin/bash -l
#SBATCH --job-name=qwen25vl-gvqa-h100
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=72:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --mail-user=lucas.ocunha@ppgia.pucpr.br
#SBATCH --mail-type=END,FAIL

# Fine-tuning distribuído Qwen2.5-VL (7B / 32B / 72B) em 8x H100 no CLUSTER.IA.
# Exemplo:
#   CONFIG=configs/gvqa/train_qwen25vl_7b_h100.yaml sbatch scripts/gvqa/slurm_train_h100.sh
#   CONFIG=configs/gvqa/train_qwen25vl_32b_h100.yaml sbatch scripts/gvqa/slurm_train_h100.sh

CONDA_ENV="${CONDA_ENV:-mestrado}"
CONFIG="${CONFIG:-configs/gvqa/train_qwen25vl_7b_h100.yaml}"
NUM_GPUS="${NUM_GPUS:-}"
DATASET_DIR="${DATASET_DIR:-}"
OUTPUT_DIR="${OUTPUT_DIR:-}"

if [[ -f /opt/conda/etc/profile.d/conda.sh ]]; then
    source /opt/conda/etc/profile.d/conda.sh
    conda activate "${CONDA_ENV}"
fi

set -euo pipefail

if [[ -z "${REPO_DIR:-}" ]]; then
    if [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/scripts/gvqa/train.py" ]]; then
        REPO_DIR="${SLURM_SUBMIT_DIR}"
    elif [[ -f "${PWD}/scripts/gvqa/train.py" ]]; then
        REPO_DIR="${PWD}"
    elif [[ -f "/users/home/lucas.ocunha/research/masters/scripts/gvqa/train.py" ]]; then
        REPO_DIR="/users/home/lucas.ocunha/research/masters"
    else
        SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
        REPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
    fi
fi

cd "${REPO_DIR}"
[[ -f "${CONFIG}" ]] || { echo "erro: YAML não encontrado: ${REPO_DIR}/${CONFIG}" >&2; exit 2; }

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-0}"
export DS_BUILD_OPS=0
export PYTHONPATH="${REPO_DIR}/src:${PYTHONPATH:-}"
if [[ -n "${HF_HOME:-}" ]]; then
    export HF_HOME
fi

EXTRA_ARGS=()
[[ -n "${DATASET_DIR}" ]] && EXTRA_ARGS+=(--dataset-dir "${DATASET_DIR}")
[[ -n "${OUTPUT_DIR}" ]] && EXTRA_ARGS+=(--output-dir "${OUTPUT_DIR}")

PYTHON_BIN="${PYTHON_BIN:-$(command -v python || command -v python3)}"

# Auto-detecta quantas GPUs realmente foram alocadas pelo Slurm (evita cuda:N out of range)
DETECTED_GPUS="$("${PYTHON_BIN}" -c 'import torch; print(torch.cuda.device_count())')"
if [[ -z "${NUM_GPUS}" ]]; then
    NUM_GPUS="${DETECTED_GPUS}"
elif (( NUM_GPUS > DETECTED_GPUS && DETECTED_GPUS > 0 )); then
    echo "[aviso] NUM_GPUS=${NUM_GPUS} excede GPUs disponíveis (${DETECTED_GPUS}); ajustando para ${DETECTED_GPUS}."
    NUM_GPUS="${DETECTED_GPUS}"
fi
if (( NUM_GPUS < 1 )); then
    echo "erro: nenhuma GPU CUDA visível neste nó (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset})." >&2
    exit 1
fi

echo "=== Qwen2.5-VL GVQA Training (${NUM_GPUS}x GPU) ==="
echo "Inicio: $(date -Iseconds) | Job: ${SLURM_JOB_ID:-local} em $(hostname)"
echo "Repo:   ${REPO_DIR}"
echo "Config: ${CONFIG}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-unset} | Detected: ${DETECTED_GPUS}"
nvidia-smi || true

if (( NUM_GPUS == 1 )); then
    "${PYTHON_BIN}" -u scripts/gvqa/train.py \
      --config "${CONFIG}" \
      "${EXTRA_ARGS[@]}"
else
    torchrun \
      --standalone \
      --nproc_per_node="${NUM_GPUS}" \
      scripts/gvqa/train.py \
      --config "${CONFIG}" \
      "${EXTRA_ARGS[@]}"
fi
