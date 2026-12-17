#!/bin/bash -l
#SBATCH --job-name=yolo26-build-nfe-full
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --mail-user=lucas.ocunha@ppgia.pucpr.br
#SBATCH --mail-type=END,FAIL

# Constrói o dataset YOLO26 COMPLETO (symlinks + labels/*.txt + data.yaml) a partir de
# /datasets/Images/nfe_sinteticas. Funciona via Slurm ou execução direta.
#
# Uso:
#   sbatch scripts/yolo_ocr/run_build_dataset_full.sh
#   OUT_DIR=/datasets/Images/nfe_sinteticas_yolo26 PAGES=first sbatch scripts/yolo_ocr/run_build_dataset_full.sh

export PYTHONNOUSERSITE=1

CONDA_ENV="${CONDA_ENV:-mestrado}"
SYNTH_DIR="${SYNTH_DIR:-/datasets/Images/nfe_sinteticas}"
OUT_DIR="${OUT_DIR:-/datasets/Images/nfe_sinteticas_yolo26}"
WORKERS="${WORKERS:-${SLURM_CPUS_PER_TASK:-16}}"
PAGES="${PAGES:-first}"
RENDER_SANITY="${RENDER_SANITY:-20}"

if [[ -f /opt/conda/etc/profile.d/conda.sh ]]; then
    source /opt/conda/etc/profile.d/conda.sh
    conda activate "${CONDA_ENV}"
fi

set -euo pipefail

if [[ -z "${REPO_DIR:-}" ]]; then
    if [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/scripts/yolo_ocr/build_dataset.py" ]]; then
        REPO_DIR="${SLURM_SUBMIT_DIR}"
    elif [[ -f "${PWD}/scripts/yolo_ocr/build_dataset.py" ]]; then
        REPO_DIR="${PWD}"
    elif [[ -f "/users/home/lucas.ocunha/research/masters/scripts/yolo_ocr/build_dataset.py" ]]; then
        REPO_DIR="/users/home/lucas.ocunha/research/masters"
    else
        SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
        REPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
    fi
fi

cd "${REPO_DIR}"
[[ -d "${SYNTH_DIR}" ]] || { echo "erro: diretório sintético não encontrado: ${SYNTH_DIR}" >&2; exit 2; }
mkdir -p "${OUT_DIR}"

export PYTHONUNBUFFERED=1
export PYTHONPATH="${REPO_DIR}/src:${PYTHONPATH:-}"
PYTHON_BIN="${PYTHON_BIN:-$(command -v python || command -v python3)}"

echo "=== YOLO26 Build Dataset (Lote Completo) ==="
echo "Inicio: $(date -Iseconds) | Job: ${SLURM_JOB_ID:-local} em $(hostname)"
echo "Input:  ${SYNTH_DIR} -> Output: ${OUT_DIR}"

"${PYTHON_BIN}" -u scripts/yolo_ocr/build_dataset.py \
  --synth-dir "${SYNTH_DIR}" \
  --out-dir "${OUT_DIR}" \
  --workers "${WORKERS}" \
  --pages "${PAGES}" \
  --render-sanity "${RENDER_SANITY}" \
  --full

echo "Fim: $(date -Iseconds)"
