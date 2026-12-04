#!/bin/bash -l
#SBATCH --job-name=qwen25vl-predict-ceap
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --mail-user=lucas.ocunha@ppgia.pucpr.br
#SBATCH --mail-type=END,FAIL

CONDA_ENV="${CONDA_ENV:-mestrado}"
MODEL="${MODEL:-Qwen/Qwen2.5-VL-7B-Instruct}"
ADAPTER_PATH="${ADAPTER_PATH:-}"
CSV_PATH="${CSV_PATH:-data/ceap_nfe_selecionadas.csv}"
OUT_DIR="${OUT_DIR:-/datasets/Images/nfe_sinteticas_gvqa/preds_ceap}"
BACKEND="${BACKEND:-vllm}"
TP_SIZE="${TP_SIZE:-2}"
LIMIT="${LIMIT:-}"

if [[ -f /opt/conda/etc/profile.d/conda.sh ]]; then
    source /opt/conda/etc/profile.d/conda.sh
    conda activate "${CONDA_ENV}"
fi

set -euo pipefail

if [[ -z "${REPO_DIR:-}" ]]; then
    if [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/scripts/gvqa/predict_real_ceap.py" ]]; then
        REPO_DIR="${SLURM_SUBMIT_DIR}"
    elif [[ -f "${PWD}/scripts/gvqa/predict_real_ceap.py" ]]; then
        REPO_DIR="${PWD}"
    elif [[ -f "/users/home/lucas.ocunha/research/masters/scripts/gvqa/predict_real_ceap.py" ]]; then
        REPO_DIR="/users/home/lucas.ocunha/research/masters"
    else
        SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
        REPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
    fi
fi

cd "${REPO_DIR}"

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export PYTHONUNBUFFERED=1
export TORCH_COMPILE_DISABLE=1
export PYTHONPATH="${REPO_DIR}/src:${PYTHONPATH:-}"
if [[ -n "${HF_HOME:-}" ]]; then
    export HF_HOME
fi

PYTHON_BIN="${PYTHON_BIN:-$(command -v python || command -v python3)}"

EXTRA_ARGS=()
[[ -n "${ADAPTER_PATH}" ]] && EXTRA_ARGS+=(--adapter-path "${ADAPTER_PATH}")
[[ -n "${LIMIT}" ]] && EXTRA_ARGS+=(--limit "${LIMIT}")

echo "=== Inferência em lote CEAP NF-e (${BACKEND}, TP=${TP_SIZE}, eager) ==="
echo "Inicio: $(date -Iseconds) | Job: ${SLURM_JOB_ID:-local} em $(hostname)"
nvidia-smi || true

"${PYTHON_BIN}" -u scripts/gvqa/predict_real_ceap.py \
  --model "${MODEL}" \
  --backend "${BACKEND}" \
  --tensor-parallel-size "${TP_SIZE}" \
  --csv "${CSV_PATH}" \
  --out-dir "${OUT_DIR}" \
  --enable-qa-fallback \
  --render-overlays 25 \
  "${EXTRA_ARGS[@]}"
