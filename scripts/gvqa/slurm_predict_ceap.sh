#!/bin/bash -l
#SBATCH --job-name=qwen25vl-predict-nfe-reais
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

# Para encadear após o treino, passe a dependência na submissão (o ID muda a cada treino):
#   TRAIN_JOB=$(sbatch --parsable scripts/gvqa/slurm_train_h100.sh)
#   sbatch --dependency=afterok:${TRAIN_JOB} scripts/gvqa/slurm_predict_ceap.sh
#
# Fluxo automático:
#   1) Faz merge do adapter LoRA (+ visual.merger) -> merged_model/ (idempotente)
#   2) Baixa cada NF-e real pelo `link_documento` de data/ceap_nfe_selecionadas.csv (62.8k docs)
#   3) Roda document_kie + items_kie + fallback gvqa_qa e grava predictions_raw.jsonl + Label Studio JSON
#
# Para paralelizar os 62.8k docs em 4 GPUs independentes depois do treino:
#   sbatch --dependency=afterok:${TRAIN_JOB} --array=0-3 scripts/gvqa/slurm_predict_ceap.sh

CONDA_ENV="${CONDA_ENV:-mestrado}"
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen2.5-VL-7B-Instruct}"
CKPT_ROOT="${CKPT_ROOT:-/datasets/Images/nfe_sinteticas_gvqa/checkpoints/qwen25vl_7b_h100}"
ADAPTER_PATH="${ADAPTER_PATH:-${CKPT_ROOT}/final_adapter}"
MERGED_DIR="${MERGED_DIR:-${CKPT_ROOT}/merged_model}"
CSV_PATH="${CSV_PATH:-data/ceap_nfe_selecionadas.csv}"
OUT_DIR="${OUT_DIR:-/datasets/Images/nfe_sinteticas_gvqa/preds_ceap_reais}"
BATCH_SIZE="${BATCH_SIZE:-24}"
DOWNLOAD_WORKERS="${DOWNLOAD_WORKERS:-8}"
LIMIT="${LIMIT:-}"
CLASSES="${CLASSES:-nfe}"          # coluna `classe` do CSV (NF-e/DANFE: rotuladas + ArcFace >= 0.95)
ORIGENS="${ORIGENS:-}"             # opcional: filtra `origem_selecao` (vazio = todas)
LOTE_SIZE="${LOTE_SIZE:-1000}"     # registros por arquivo em OUT_DIR/lotes/shard_XXX/predictions_NNNNN.jsonl
# Nº de shards fixo: permite reenviar só um shard (ex.: NUM_SHARDS=32 sbatch --array=7 ...) sem mudar a divisão.
NUM_SHARDS="${NUM_SHARDS:-${SLURM_ARRAY_TASK_COUNT:-1}}"
SHARD_ID="${SHARD_ID:-${SLURM_ARRAY_TASK_ID:-0}}"
RENDER_OVERLAYS="${RENDER_OVERLAYS:-10}"
MODEL_VERSION="${MODEL_VERSION:-qwen25vl_gvqa_$(basename "${CKPT_ROOT}")}"   # rótulo das predições no Label Studio

# Ignora pacotes em ~/.local (ex.: torch/torchaudio cu13 instalados com --user) e usa só os do env conda.
export PYTHONNOUSERSITE=1
# vLLM: sobe o EngineCore com spawn (fork quebra porque a CUDA já foi tocada no processo pai).
export VLLM_WORKER_MULTIPROC_METHOD=spawn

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
export VLLM_TORCH_COMPILE_LEVEL=0
export PYTHONPATH="${REPO_DIR}/src:${PYTHONPATH:-}"
if [[ -n "${HF_HOME:-}" ]]; then
    export HF_HOME
fi

# Prefere o python do env ativo: se o sbatch saiu de um shell já com o env ativo, o `bash -l` refaz o
# PATH e o `conda activate` vira no-op, e `python` cairia no base (sem torch).
if [[ -z "${PYTHON_BIN:-}" && -n "${CONDA_PREFIX:-}" && -x "${CONDA_PREFIX}/bin/python" \
      && "$(basename "${CONDA_PREFIX}")" == "${CONDA_ENV}" ]]; then
    PYTHON_BIN="${CONDA_PREFIX}/bin/python"
fi
PYTHON_BIN="${PYTHON_BIN:-$(command -v python || command -v python3)}"
echo "[env] PYTHON_BIN=${PYTHON_BIN}"

# Se final_adapter não existir, tenta o último checkpoint-* gerado pelo Trainer
if [[ ! -d "${ADAPTER_PATH}" ]]; then
    LATEST_CKPT="$(ls -1d "${CKPT_ROOT}"/checkpoint-* 2>/dev/null | sort -V | tail -n 1 || true)"
    if [[ -n "${LATEST_CKPT}" ]]; then
        echo "[aviso] final_adapter não encontrado; usando último checkpoint: ${LATEST_CKPT}"
        ADAPTER_PATH="${LATEST_CKPT}"
    else
        echo "erro: adapter não encontrado em ${ADAPTER_PATH} nem em ${CKPT_ROOT}/checkpoint-*" >&2
        exit 2
    fi
fi

# Só consolida o resumo de todos os shards (job dependente no fim do array).
if [[ "${SUMMARIZE_ONLY:-0}" == "1" ]]; then
    echo "=== Resumo consolidado de ${OUT_DIR}/lotes ==="
    "${PYTHON_BIN}" -u scripts/gvqa/predict_real_ceap.py --out-dir "${OUT_DIR}" --summarize-all
    cat "${OUT_DIR}"/lotes/shard_*/failed_downloads.jsonl 2>/dev/null | wc -l | xargs echo "Downloads com falha (todos os shards):"
    exit 0
fi

echo "=== [1/2] Merge LoRA + visual.merger ==="
echo "Inicio: $(date -Iseconds) | Job: ${SLURM_JOB_ID:-local} em $(hostname)"
nvidia-smi || true

# Usa lock para evitar colisão se rodar em --array=0-3
MERGED_LOCK="${CKPT_ROOT}/.merge.lock"
mkdir -p "${CKPT_ROOT}"
flock "${MERGED_LOCK}" "${PYTHON_BIN}" -u scripts/gvqa/merge_lora.py \
  --base-model "${BASE_MODEL}" \
  --adapter-path "${ADAPTER_PATH}" \
  --out-dir "${MERGED_DIR}"

# Detecta backend (prefere vLLM se instalado; caso contrário cai para HF Transformers)
if [[ -z "${BACKEND:-}" ]]; then
    if "${PYTHON_BIN}" -c "import vllm" 2>/dev/null; then
        BACKEND="vllm"
    else
        echo "[aviso] vLLM não instalado; usando backend HF Transformers."
        BACKEND="hf"
    fi
fi

TP_SIZE="${TP_SIZE:-$("${PYTHON_BIN}" -c 'import torch; print(max(1, torch.cuda.device_count()))')}"

# Preflight sem GPU (segundos): confere config/tokenizer/processor contra o que o vLLM lê.
if [[ "${BACKEND}" == "vllm" && "${SKIP_PREFLIGHT:-0}" != "1" ]]; then
    echo "=== Preflight vLLM ==="
    "${PYTHON_BIN}" -u scripts/gvqa/preflight_vllm.py --model "${MERGED_DIR}" || {
        echo "[erro] preflight falhou; veja acima (SKIP_PREFLIGHT=1 pula)."; exit 1; }
fi

EXTRA_ARGS=()
[[ -n "${LIMIT}" ]] && EXTRA_ARGS+=(--limit "${LIMIT}")

echo "=== [2/2] Inferência nas NF-es reais via link_documento (${BACKEND}, TP=${TP_SIZE}) ==="
echo "CSV: ${CSV_PATH} | classes: ${CLASSES} | shard ${SHARD_ID}/${NUM_SHARDS} | OUT: ${OUT_DIR}/lotes"

"${PYTHON_BIN}" -u scripts/gvqa/predict_real_ceap.py \
  --model "${MERGED_DIR}" \
  --model-version "${MODEL_VERSION}" \
  --backend "${BACKEND}" \
  --tensor-parallel-size "${TP_SIZE}" \
  --csv "${CSV_PATH}" \
  --prefer-url \
  --download-workers "${DOWNLOAD_WORKERS}" \
  --batch-size "${BATCH_SIZE}" \
  --image-format jpg \
  --out-dir "${OUT_DIR}" \
  --enable-qa-fallback \
  --render-overlays "${RENDER_OVERLAYS}" \
  --classes "${CLASSES}" \
  --origens "${ORIGENS}" \
  --lote-size "${LOTE_SIZE}" \
  --shard-id "${SHARD_ID}" \
  --num-shards "${NUM_SHARDS}" \
  "${EXTRA_ARGS[@]}"

echo "Fim: $(date -Iseconds)"
