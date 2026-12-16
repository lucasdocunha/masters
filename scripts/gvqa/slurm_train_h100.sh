#!/bin/bash -l
#SBATCH --job-name=qwen25vl-gvqa-h100
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=72:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --mail-user=lucas.ocunha@ppgia.pucpr.br
#SBATCH --mail-type=END,FAIL

# Fine-tuning Qwen2.5-VL (7B / 32B / 72B) no CLUSTER.IA.
# Padrão: 1x H100 (80GB), suficiente para o 7B LoRA bf16.
# Para escalar para 2/4/8 GPUs (ex.: 32B ou 72B), basta sobrescrever no sbatch
# (o script auto-detecta quantas GPUs foram alocadas). Reserve ~(dataloader_num_workers + 2) CPUs por GPU
# (a config do 7B usa 8 workers):
#   sbatch scripts/gvqa/slurm_train_h100.sh                                                # 1x H100 (7B)
#   sbatch --gres=gpu:2 --cpus-per-task=20 --mem=128G scripts/gvqa/slurm_train_h100.sh     # 2x H100 (7B mais rápido)
#   CONFIG=configs/gvqa/train_qwen25vl_32b_h100.yaml sbatch --gres=gpu:4 --cpus-per-task=40 --mem=192G scripts/gvqa/slurm_train_h100.sh
#
# Benchmark / diagnóstico (rodar ANTES do treino longo):
#   MAX_STEPS=20 OUTPUT_DIR=/datasets/Images/nfe_sinteticas_gvqa/checkpoints/bench sbatch --time=01:00:00 scripts/gvqa/slurm_train_h100.sh
#   INSPECT_ONLY=1 sbatch --time=01:00:00 scripts/gvqa/slurm_train_h100.sh   # só mede o tamanho das conversas agrupadas
#
# Variáveis opcionais: CONFIG, NUM_GPUS, DATASET_DIR, OUTPUT_DIR, MAX_STEPS, RESUME (caminho de checkpoint-*),
#                      INSPECT_ONLY=1, INSPECT_N (padrão 500), GPU_MONITOR=0 (desliga o log de utilização da GPU)

CONDA_ENV="${CONDA_ENV:-mestrado}"
CONFIG="${CONFIG:-configs/gvqa/train_qwen25vl_7b_h100.yaml}"
NUM_GPUS="${NUM_GPUS:-}"
DATASET_DIR="${DATASET_DIR:-}"
OUTPUT_DIR="${OUTPUT_DIR:-}"
MAX_STEPS="${MAX_STEPS:-}"
RESUME="${RESUME:-}"
INSPECT_ONLY="${INSPECT_ONLY:-0}"
INSPECT_N="${INSPECT_N:-500}"
GPU_MONITOR="${GPU_MONITOR:-1}"

# Ignora pacotes em ~/.local (ex.: torch cu130 instalado com --user) e usa só os do env conda.
export PYTHONNOUSERSITE=1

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
[[ -n "${MAX_STEPS}" ]] && EXTRA_ARGS+=(--max-steps "${MAX_STEPS}")
[[ -n "${RESUME}" ]] && EXTRA_ARGS+=(--resume-from-checkpoint "${RESUME}")

PYTHON_BIN="${PYTHON_BIN:-$(command -v python || command -v python3)}"

if [[ "${INSPECT_ONLY}" == "1" ]]; then
    echo "=== Inspeção do agrupamento por imagem (${CONFIG}, n=${INSPECT_N}) ==="
    exec "${PYTHON_BIN}" -u scripts/gvqa/inspect_group_lengths.py --config "${CONFIG}" --num "${INSPECT_N}"
fi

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
"${PYTHON_BIN}" - <<'PY' || true
import importlib.util, torch, transformers
fa = importlib.util.find_spec("flash_attn") is not None
print(f"torch {torch.__version__} (CUDA {torch.version.cuda}) | transformers {transformers.__version__} | flash_attn: {'sim' if fa else 'NÃO (atenção cai para sdpa, bem mais lenta no ViT)'}")
PY

# Log de utilização da GPU a cada 30 s: SM% baixo (< ~85%) indica gargalo no dataloader/CPU.
if [[ "${GPU_MONITOR}" == "1" ]] && command -v nvidia-smi >/dev/null; then
    GPU_LOG="gpu_util_${SLURM_JOB_ID:-local}.log"
    nvidia-smi dmon -s um -d 30 -o T > "${GPU_LOG}" 2>&1 &
    GPU_MON_PID=$!
    trap 'kill "${GPU_MON_PID}" 2>/dev/null || true' EXIT
    echo "GPU monitor: ${REPO_DIR}/${GPU_LOG}"
fi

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
