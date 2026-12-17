#!/bin/bash -l
#SBATCH --job-name=yolo26-ocr-smoke
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --mail-user=lucas.ocunha@ppgia.pucpr.br
#SBATCH --mail-type=END,FAIL

# Smoke test ponta a ponta YOLO26 + solutions.OCR (PP-OCRv6) em 1x H100:
#   1) gera mini-dataset YOLO (N_SYNTH docs sintéticos, symlinks)
#   2) treina YOLO26 por poucas épocas (EPOCHS, padrão 3)
#   3) roda solutions.OCR (PP-OCRv6) em N_IMAGES NF-es reais e salva overlays + resumo CEAP
#
# Uso:
#   sbatch scripts/yolo_ocr/slurm_smoke_h100.sh
#   N_SYNTH=400 EPOCHS=5 N_IMAGES=10 sbatch scripts/yolo_ocr/slurm_smoke_h100.sh
#   SKIP_TRAIN=1 WEIGHTS=/caminho/best.pt sbatch scripts/yolo_ocr/slurm_smoke_h100.sh

export PYTHONNOUSERSITE=1

CONDA_ENV="${CONDA_ENV:-mestrado}"
CONFIG="${CONFIG:-configs/yolo_ocr/train_yolo26_h100.yaml}"
MODEL="${MODEL:-yolo26n.pt}"
SYNTH_DIR="${SYNTH_DIR:-/datasets/Images/nfe_sinteticas}"
N_SYNTH="${N_SYNTH:-400}"
EPOCHS="${EPOCHS:-3}"
IMGSZ="${IMGSZ:-1280}"
N_IMAGES="${N_IMAGES:-10}"
RECOGNIZER="${RECOGNIZER:-paddleocr}"
OUT_ROOT="${OUT_ROOT:-/datasets/Images/nfe_sinteticas_yolo26/smoke/${SLURM_JOB_ID:-local}}"
CSV_PATH="${CSV_PATH:-data/ceap_nfe_selecionadas.csv}"
SKIP_TRAIN="${SKIP_TRAIN:-0}"
PREFER_URL="${PREFER_URL:-1}"

if [[ -f /opt/conda/etc/profile.d/conda.sh ]]; then
    source /opt/conda/etc/profile.d/conda.sh
    conda activate "${CONDA_ENV}"
fi

set -euo pipefail

if [[ -z "${REPO_DIR:-}" ]]; then
    if [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/scripts/yolo_ocr/train.py" ]]; then
        REPO_DIR="${SLURM_SUBMIT_DIR}"
    elif [[ -f "/users/home/lucas.ocunha/research/masters/scripts/yolo_ocr/train.py" ]]; then
        REPO_DIR="/users/home/lucas.ocunha/research/masters"
    else
        SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
        REPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
    fi
fi
cd "${REPO_DIR}"

export PYTHONUNBUFFERED=1
export PYTHONPATH="${REPO_DIR}/src:${PYTHONPATH:-}"
PYTHON_BIN="${PYTHON_BIN:-$(command -v python || command -v python3)}"

DATA_DIR="${OUT_ROOT}/dataset"
TRAIN_PROJECT="${OUT_ROOT}/runs"
TRAIN_NAME="smoke_yolo26"
PRED_DIR="${OUT_ROOT}/preds"
WEIGHTS="${WEIGHTS:-${TRAIN_PROJECT}/${TRAIN_NAME}/weights/best.pt}"
mkdir -p "${OUT_ROOT}"

echo "=== Smoke YOLO26 + solutions.OCR | Job ${SLURM_JOB_ID:-local} em $(hostname) | $(date -Iseconds) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv || true
"${PYTHON_BIN}" - <<'PY'
import sys, torch, ultralytics
assert sys.version_info >= (3, 11), f"solutions.OCR (PP-OCRv6 ONNX) requer Python >= 3.11, encontrado {sys.version}"
print(f"Python {sys.version.split()[0]} | torch {torch.__version__} (GPU={torch.cuda.is_available()}) | ultralytics {ultralytics.__version__}")
PY

if [[ "${SKIP_TRAIN}" != "1" ]]; then
    echo "=== [1/3] Build mini-dataset YOLO (${N_SYNTH} docs) ==="
    "${PYTHON_BIN}" -u scripts/yolo_ocr/build_dataset.py \
      --synth-dir "${SYNTH_DIR}" \
      --out-dir "${DATA_DIR}" \
      --limit "${N_SYNTH}" \
      --workers "${SLURM_CPUS_PER_TASK:-8}" \
      --render-sanity 5

    echo "=== [2/3] Treino curto YOLO26 (${MODEL}, ${EPOCHS} épocas, imgsz=${IMGSZ}) ==="
    T0=$(date +%s)
    "${PYTHON_BIN}" -u scripts/yolo_ocr/train.py \
      --config "${CONFIG}" \
      --model "${MODEL}" \
      --data "${DATA_DIR}/data.yaml" \
      --project "${TRAIN_PROJECT}" \
      --name "${TRAIN_NAME}" \
      --epochs "${EPOCHS}" \
      --imgsz "${IMGSZ}" \
      --device 0
    echo "Treino levou $(( $(date +%s) - T0 )) s"
fi

[[ -f "${WEIGHTS}" ]] || { echo "erro: pesos não encontrados em ${WEIGHTS}" >&2; exit 2; }

echo "=== [3/3] Inferência solutions.OCR em ${N_IMAGES} NF-es reais ==="
EXTRA_ARGS=()
[[ "${PREFER_URL}" == "1" ]] && EXTRA_ARGS+=(--prefer-url)
T0=$(date +%s)
"${PYTHON_BIN}" -u scripts/yolo_ocr/predict_real_ceap.py \
  --weights "${WEIGHTS}" \
  --model-version "yolo26_smoke_${SLURM_JOB_ID:-local}" \
  --imgsz "${IMGSZ}" \
  --recognizer "${RECOGNIZER}" \
  --csv "${CSV_PATH}" \
  --limit "${N_IMAGES}" \
  --batch-size 4 \
  --download-workers 4 \
  --image-format jpg \
  --render-overlays "${N_IMAGES}" \
  --out-dir "${PRED_DIR}" \
  "${EXTRA_ARGS[@]}"
echo "Inferência levou $(( $(date +%s) - T0 )) s"

echo "=== Resultado ==="
echo "Weights:   ${WEIGHTS}"
echo "Predições: ${PRED_DIR}"
echo "Overlays:  ${PRED_DIR}/overlays"
ls -1 "${PRED_DIR}/overlays" 2>/dev/null || echo "[aviso] nenhum overlay gerado"
echo "Fim: $(date -Iseconds)"
