#!/bin/bash -l
#SBATCH --job-name=yolo26-ocr-predict-nfe
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --time=48:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --mail-user=lucas.ocunha@ppgia.pucpr.br
#SBATCH --mail-type=END,FAIL

# Inferência em lote nas NF-es reais do CEAP usando YOLO26 treinado + Ultralytics solutions.OCR (PP-OCRv6).
#
# Para encadear após o treino:
#   TRAIN_JOB=$(sbatch --parsable scripts/yolo_ocr/slurm_train_h100.sh)
#   sbatch --dependency=afterok:${TRAIN_JOB} scripts/yolo_ocr/slurm_predict_ceap.sh
#
# Para paralelizar os 62.8k docs em 4 GPUs:
#   sbatch --dependency=afterok:${TRAIN_JOB} --array=0-3 scripts/yolo_ocr/slurm_predict_ceap.sh

export PYTHONNOUSERSITE=1

CONDA_ENV="${CONDA_ENV:-mestrado}"
RUN_DIR="${RUN_DIR:-/datasets/Images/nfe_sinteticas_yolo26/runs/yolo26m_nfe_1280}"
WEIGHTS="${WEIGHTS:-${RUN_DIR}/weights/best.pt}"
CSV_PATH="${CSV_PATH:-data/ceap_nfe_selecionadas.csv}"
OUT_DIR="${OUT_DIR:-/datasets/Images/nfe_sinteticas_yolo26/preds_ceap_reais}"
IMGSZ="${IMGSZ:-1280}"
CONF="${CONF:-0.25}"
RECOGNIZER="${RECOGNIZER:-paddleocr}"    # "paddleocr" (PP-OCRv6 ONNX) ou "tensorrt"
BATCH_SIZE="${BATCH_SIZE:-32}"
DOWNLOAD_WORKERS="${DOWNLOAD_WORKERS:-8}"
LIMIT="${LIMIT:-}"
MODEL_VERSION="${MODEL_VERSION:-yolo26_ocr_$(basename "${RUN_DIR}")}"

if [[ -f /opt/conda/etc/profile.d/conda.sh ]]; then
    source /opt/conda/etc/profile.d/conda.sh
    conda activate "${CONDA_ENV}"
fi

set -euo pipefail

if [[ -z "${REPO_DIR:-}" ]]; then
    if [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/scripts/yolo_ocr/predict_real_ceap.py" ]]; then
        REPO_DIR="${SLURM_SUBMIT_DIR}"
    elif [[ -f "${PWD}/scripts/yolo_ocr/predict_real_ceap.py" ]]; then
        REPO_DIR="${PWD}"
    elif [[ -f "/users/home/lucas.ocunha/research/masters/scripts/yolo_ocr/predict_real_ceap.py" ]]; then
        REPO_DIR="/users/home/lucas.ocunha/research/masters"
    else
        SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
        REPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
    fi
fi

cd "${REPO_DIR}"
[[ -f "${WEIGHTS}" ]] || { echo "erro: pesos YOLO26 não encontrados em ${WEIGHTS}" >&2; exit 2; }

export PYTHONUNBUFFERED=1
export PYTHONPATH="${REPO_DIR}/src:${PYTHONPATH:-}"
PYTHON_BIN="${PYTHON_BIN:-$(command -v python || command -v python3)}"

"${PYTHON_BIN}" - <<'PY'
import sys, torch, ultralytics
assert sys.version_info >= (3, 11), f"solutions.OCR (PP-OCRv6 ONNX) requer Python >= 3.11, encontrado {sys.version}"
print(f"Python {sys.version.split()[0]} | torch {torch.__version__} | ultralytics {ultralytics.__version__}")
PY

EXTRA_ARGS=()
[[ -n "${LIMIT}" ]] && EXTRA_ARGS+=(--limit "${LIMIT}")

echo "=== YOLO26 + Ultralytics solutions.OCR nas NF-es reais (recognizer=${RECOGNIZER}) ==="
echo "Inicio: $(date -Iseconds) | Job: ${SLURM_JOB_ID:-local} em $(hostname)"
echo "Weights: ${WEIGHTS} | CSV: ${CSV_PATH} | OUT: ${OUT_DIR}"
nvidia-smi --query-gpu=name,memory.total --format=csv || true

"${PYTHON_BIN}" -u scripts/yolo_ocr/predict_real_ceap.py \
  --weights "${WEIGHTS}" \
  --model-version "${MODEL_VERSION}" \
  --imgsz "${IMGSZ}" \
  --conf "${CONF}" \
  --recognizer "${RECOGNIZER}" \
  --csv "${CSV_PATH}" \
  --prefer-url \
  --download-workers "${DOWNLOAD_WORKERS}" \
  --batch-size "${BATCH_SIZE}" \
  --image-format jpg \
  --out-dir "${OUT_DIR}" \
  --render-overlays 25 \
  "${EXTRA_ARGS[@]}"

echo "Fim: $(date -Iseconds)"
