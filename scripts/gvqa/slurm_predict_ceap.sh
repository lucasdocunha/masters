#!/bin/bash
#SBATCH --job-name=qwen25vl-predict-ceap
#SBATCH --partition=dev
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=logs/slurm_gvqa_predict_%j.out
#SBATCH --error=logs/slurm_gvqa_predict_%j.err

set -euo pipefail

cd /home/lucas.ocunha/masters
mkdir -p logs

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export PYTHONUNBUFFERED=1
export HF_HOME="${HF_HOME:-/media/ssd2/lucas.ocunha/.cache/huggingface}"
export PYTHONPATH="${PWD}/src:${PYTHONPATH:-}"

MODEL="${MODEL:-Qwen/Qwen2.5-VL-7B-Instruct}"
ADAPTER_PATH="${ADAPTER_PATH:?Defina ADAPTER_PATH com o diretório do adapter LoRA ou checkpoint}"
CSV_PATH="${CSV_PATH:-data/ceap_nfe_selecionadas.csv}"
OUT_DIR="${OUT_DIR:-/media/ssd2/lucas.ocunha/gvqa_nfe/preds_ceap}"
BACKEND="${BACKEND:-vllm}"
TP_SIZE="${TP_SIZE:-2}"
LIMIT="${LIMIT:-}"

EXTRA_ARGS=()
[[ -n "${LIMIT}" ]] && EXTRA_ARGS+=(--limit "${LIMIT}")

echo "=== Inferência em lote CEAP NF-e (${BACKEND}, TP=${TP_SIZE}) ==="
uv run python scripts/gvqa/predict_real_ceap.py \
  --model "${MODEL}" \
  --adapter-path "${ADAPTER_PATH}" \
  --backend "${BACKEND}" \
  --tensor-parallel-size "${TP_SIZE}" \
  --csv "${CSV_PATH}" \
  --out-dir "${OUT_DIR}" \
  --enable-qa-fallback \
  --render-overlays 25 \
  "${EXTRA_ARGS[@]}"
