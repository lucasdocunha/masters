#!/bin/bash -l
#SBATCH --job-name=yolo26-nfe-h100
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --mail-user=lucas.ocunha@ppgia.pucpr.br
#SBATCH --mail-type=END,FAIL

# Fine-tuning YOLO26 (77 classes NF-e) no CLUSTER.IA para uso no Ultralytics solutions.OCR.
#
# Uso:
#   sbatch scripts/yolo_ocr/slurm_train_h100.sh
#   MODEL=yolo26l.pt NAME=yolo26l_nfe_1280 sbatch scripts/yolo_ocr/slurm_train_h100.sh
#   sbatch --gres=gpu:2 --cpus-per-task=20 --mem=128G scripts/yolo_ocr/slurm_train_h100.sh
#   RESUME=/datasets/Images/nfe_sinteticas_yolo26/runs/yolo26m_nfe_1280/weights/last.pt sbatch scripts/yolo_ocr/slurm_train_h100.sh

export PYTHONNOUSERSITE=1

CONDA_ENV="${CONDA_ENV:-mestrado}"
CONFIG="${CONFIG:-configs/yolo_ocr/train_yolo26_h100.yaml}"
MODEL="${MODEL:-}"
DATA_YAML="${DATA_YAML:-}"
PROJECT="${PROJECT:-}"
NAME="${NAME:-}"
EPOCHS="${EPOCHS:-}"
IMGSZ="${IMGSZ:-}"
BATCH="${BATCH:-}"
RESUME="${RESUME:-}"

if [[ -f /opt/conda/etc/profile.d/conda.sh ]]; then
    source /opt/conda/etc/profile.d/conda.sh
    conda activate "${CONDA_ENV}"
fi

set -euo pipefail

if [[ -z "${REPO_DIR:-}" ]]; then
    if [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/scripts/yolo_ocr/train.py" ]]; then
        REPO_DIR="${SLURM_SUBMIT_DIR}"
    elif [[ -f "${PWD}/scripts/yolo_ocr/train.py" ]]; then
        REPO_DIR="${PWD}"
    elif [[ -f "/users/home/lucas.ocunha/research/masters/scripts/yolo_ocr/train.py" ]]; then
        REPO_DIR="/users/home/lucas.ocunha/research/masters"
    else
        SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
        REPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
    fi
fi

cd "${REPO_DIR}"
[[ -f "${CONFIG}" ]] || { echo "erro: YAML não encontrado: ${REPO_DIR}/${CONFIG}" >&2; exit 2; }

export PYTHONUNBUFFERED=1
export PYTHONPATH="${REPO_DIR}/src:${PYTHONPATH:-}"
PYTHON_BIN="${PYTHON_BIN:-$(command -v python || command -v python3)}"

DETECTED_GPUS="$("${PYTHON_BIN}" -c 'import torch; print(torch.cuda.device_count())')"
if (( DETECTED_GPUS < 1 )); then
    echo "erro: nenhuma GPU CUDA visível neste nó." >&2
    exit 1
fi
DEVICE="${DEVICE:-$(seq -s, 0 $((DETECTED_GPUS - 1)))}"

EXTRA_ARGS=(--device "${DEVICE}")
[[ -n "${MODEL}" ]] && EXTRA_ARGS+=(--model "${MODEL}")
[[ -n "${DATA_YAML}" ]] && EXTRA_ARGS+=(--data "${DATA_YAML}")
[[ -n "${PROJECT}" ]] && EXTRA_ARGS+=(--project "${PROJECT}")
[[ -n "${NAME}" ]] && EXTRA_ARGS+=(--name "${NAME}")
[[ -n "${EPOCHS}" ]] && EXTRA_ARGS+=(--epochs "${EPOCHS}")
[[ -n "${IMGSZ}" ]] && EXTRA_ARGS+=(--imgsz "${IMGSZ}")
[[ -n "${BATCH}" ]] && EXTRA_ARGS+=(--batch "${BATCH}")
[[ -n "${RESUME}" ]] && EXTRA_ARGS+=(--resume "${RESUME}")

echo "=== YOLO26 NF-e Training (${DETECTED_GPUS}x GPU: device=${DEVICE}) ==="
echo "Inicio: $(date -Iseconds) | Job: ${SLURM_JOB_ID:-local} em $(hostname)"
echo "Config: ${CONFIG}"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
"${PYTHON_BIN}" -c "import torch, ultralytics; print(f'torch {torch.__version__} | ultralytics {ultralytics.__version__}')"

"${PYTHON_BIN}" -u scripts/yolo_ocr/train.py \
  --config "${CONFIG}" \
  "${EXTRA_ARGS[@]}"

echo "Fim: $(date -Iseconds)"
