#!/bin/bash -l
#SBATCH --job-name=gvqa-build-nfe-full
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --mail-user=lucas.ocunha@ppgia.pucpr.br
#SBATCH --mail-type=END,FAIL

# Constrói o dataset multi-tarefa GVQA COMPLETO a partir de /datasets/Images/nfe_sinteticas.
# Funciona via Slurm (`sbatch scripts/gvqa/run_build_dataset_full.sh`)
# ou execução direta (`bash scripts/gvqa/run_build_dataset_full.sh`).
#
# Overrides opcionais via variáveis de ambiente:
#   CONDA_ENV=mestrado
#   REPO_DIR=/users/home/lucas.ocunha/research/masters
#   SYNTH_DIR=/datasets/Images/nfe_sinteticas
#   OUT_DIR=/datasets/Images/nfe_sinteticas_gvqa
#   WORKERS=16
#   PAGES=first   # ou "all"

# ============================ CONFIGURAÇÃO ===================================
CONDA_ENV="${CONDA_ENV:-mestrado}"
CONFIG="${CONFIG:-configs/gvqa/dataset_nfe_50k.yaml}"
SYNTH_DIR="${SYNTH_DIR:-/datasets/Images/nfe_sinteticas}"
OUT_DIR="${OUT_DIR:-/datasets/Images/nfe_sinteticas_gvqa}"
WORKERS="${WORKERS:-${SLURM_CPUS_PER_TASK:-16}}"
PAGES="${PAGES:-first}"
RENDER_SANITY="${RENDER_SANITY:-20}"
# =============================================================================

# Ativa conda antes de `set -u` (scripts de ativação do conda usam vars indefinidas)
if [[ -f /opt/conda/etc/profile.d/conda.sh ]]; then
    source /opt/conda/etc/profile.d/conda.sh
    conda activate "${CONDA_ENV}"
fi

set -euo pipefail

# Resolve REPO_DIR sem depender de BASH_SOURCE (que no sbatch vira /var/spool/slurmd/...)
if [[ -z "${REPO_DIR:-}" ]]; then
    if [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/scripts/gvqa/build_dataset.py" ]]; then
        REPO_DIR="${SLURM_SUBMIT_DIR}"
    elif [[ -f "${PWD}/scripts/gvqa/build_dataset.py" ]]; then
        REPO_DIR="${PWD}"
    elif [[ -f "/users/home/lucas.ocunha/research/masters/scripts/gvqa/build_dataset.py" ]]; then
        REPO_DIR="/users/home/lucas.ocunha/research/masters"
    else
        SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
        REPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
    fi
fi

cd "${REPO_DIR}"
[[ -f "${CONFIG}" ]] || { echo "erro: YAML não encontrado: ${REPO_DIR}/${CONFIG}" >&2; exit 2; }
[[ -d "${SYNTH_DIR}" ]] || { echo "erro: diretório de entrada não encontrado: ${SYNTH_DIR}" >&2; exit 2; }
mkdir -p "${OUT_DIR}"

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="${REPO_DIR}/src:${PYTHONPATH:-}"

PYTHON_BIN="${PYTHON_BIN:-$(command -v python || command -v python3)}"

echo "=== GVQA Build Dataset (Lote Completo) ==="
echo "Inicio:  $(date -Iseconds)"
echo "Job:     ${SLURM_JOB_ID:-local} em $(hostname)"
echo "Python:  ${PYTHON_BIN}"
echo "Repo:    ${REPO_DIR}"
echo "Input:   ${SYNTH_DIR}"
echo "Output:  ${OUT_DIR}"
echo "Workers: ${WORKERS} | Pages: ${PAGES}"

"${PYTHON_BIN}" -u scripts/gvqa/build_dataset.py \
  --config "${CONFIG}" \
  --synth-dir "${SYNTH_DIR}" \
  --out-dir "${OUT_DIR}" \
  --workers "${WORKERS}" \
  --pages "${PAGES}" \
  --render-sanity "${RENDER_SANITY}" \
  --full

echo "Fim:     $(date -Iseconds)"
du -sh "${OUT_DIR}" || true
