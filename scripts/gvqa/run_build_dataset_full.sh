#!/bin/bash
#SBATCH --job-name=gvqa-build-nfe-full
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/slurm_build_gvqa_full_%j.out
#SBATCH --error=logs/slurm_build_gvqa_full_%j.err

# Constrói o dataset multi-tarefa GVQA COMPLETO a partir de /datasets/Images/nfe_sinteticas.
# Funciona tanto direto (`bash scripts/gvqa/run_build_dataset_full.sh`)
# quanto via Slurm (`sbatch scripts/gvqa/run_build_dataset_full.sh`).
#
# Overrides opcionais via variáveis de ambiente:
#   SYNTH_DIR=/datasets/Images/nfe_sinteticas
#   OUT_DIR=/datasets/Images/nfe_sinteticas_gvqa
#   WORKERS=32
#   PAGES=first   # ou "all"
#   PYTHON_BIN=python

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

mkdir -p logs

export PYTHONUNBUFFERED=1
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"

PYTHON_BIN="${PYTHON_BIN:-python}"
CONFIG="${CONFIG:-configs/gvqa/dataset_nfe_50k.yaml}"
SYNTH_DIR="${SYNTH_DIR:-/datasets/Images/nfe_sinteticas}"
OUT_DIR="${OUT_DIR:-/datasets/Images/nfe_sinteticas_gvqa}"
WORKERS="${WORKERS:-32}"
PAGES="${PAGES:-first}"
RENDER_SANITY="${RENDER_SANITY:-20}"

echo "=== GVQA Build Dataset (Lote Completo) ==="
echo "Repo:    ${REPO_ROOT}"
echo "Input:   ${SYNTH_DIR}"
echo "Output:  ${OUT_DIR}"
echo "Workers: ${WORKERS} | Pages: ${PAGES}"

exec "${PYTHON_BIN}" -u scripts/gvqa/build_dataset.py \
  --config "${CONFIG}" \
  --synth-dir "${SYNTH_DIR}" \
  --out-dir "${OUT_DIR}" \
  --workers "${WORKERS}" \
  --pages "${PAGES}" \
  --render-sanity "${RENDER_SANITY}" \
  --full
