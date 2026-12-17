#!/bin/bash -l
#SBATCH --job-name=qwen25vl-gvqa-smoke
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --mail-user=lucas.ocunha@ppgia.pucpr.br
#SBATCH --mail-type=END,FAIL

# Smoke test ponta a ponta do GVQA em 1x H100:
#   1) treino LoRA curtinho (MAX_STEPS passos, 400 amostras sintéticas, sem eval)
#   2) inferência com o adapter em N_IMAGES NF-es reais (backend HF, sem merge)
#   3) salva predições + imagens com as caixas desenhadas em ${OUT_ROOT}/preds/overlays/
#
# Uso (da raiz do repo):
#   sbatch scripts/gvqa/slurm_smoke_h100.sh
#   MAX_STEPS=50 N_IMAGES=10 sbatch scripts/gvqa/slurm_smoke_h100.sh
#   SKIP_TRAIN=1 ADAPTER_PATH=/caminho/final_adapter sbatch scripts/gvqa/slurm_smoke_h100.sh   # só inferência
#
# Variáveis opcionais: CONDA_ENV, CONFIG, MAX_STEPS (30), N_IMAGES (10), OUT_ROOT, CSV_PATH,
#                      SKIP_TRAIN=1, ADAPTER_PATH, PREFER_URL=1 (sempre baixa pelo link_documento)

# Ignora pacotes em ~/.local e usa só os do env conda.
export PYTHONNOUSERSITE=1

CONDA_ENV="${CONDA_ENV:-mestrado}"
CONFIG="${CONFIG:-configs/gvqa/train_qwen25vl_7b_smoke.yaml}"
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen2.5-VL-7B-Instruct}"
MAX_STEPS="${MAX_STEPS:-30}"
N_IMAGES="${N_IMAGES:-10}"
OUT_ROOT="${OUT_ROOT:-/datasets/Images/nfe_sinteticas_gvqa/smoke/${SLURM_JOB_ID:-local}}"
CSV_PATH="${CSV_PATH:-data/ceap_nfe_selecionadas.csv}"
SKIP_TRAIN="${SKIP_TRAIN:-0}"
PREFER_URL="${PREFER_URL:-0}"

if [[ -f /opt/conda/etc/profile.d/conda.sh ]]; then
    source /opt/conda/etc/profile.d/conda.sh
    conda activate "${CONDA_ENV}"
fi

set -euo pipefail

if [[ -z "${REPO_DIR:-}" ]]; then
    if [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/scripts/gvqa/train.py" ]]; then
        REPO_DIR="${SLURM_SUBMIT_DIR}"
    elif [[ -f "/users/home/lucas.ocunha/research/masters/scripts/gvqa/train.py" ]]; then
        REPO_DIR="/users/home/lucas.ocunha/research/masters"
    else
        SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
        REPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
    fi
fi
cd "${REPO_DIR}"

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="${REPO_DIR}/src:${PYTHONPATH:-}"

PYTHON_BIN="${PYTHON_BIN:-$(command -v python || command -v python3)}"
TRAIN_DIR="${OUT_ROOT}/train"
PRED_DIR="${OUT_ROOT}/preds"
ADAPTER_PATH="${ADAPTER_PATH:-${TRAIN_DIR}/final_adapter}"
mkdir -p "${OUT_ROOT}"

echo "=== Smoke GVQA | Job ${SLURM_JOB_ID:-local} em $(hostname) | $(date -Iseconds) ==="
echo "Repo: ${REPO_DIR} | Python: ${PYTHON_BIN} | Saída: ${OUT_ROOT}"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
"${PYTHON_BIN}" - <<'PY'
import importlib.util, torch, transformers, peft
fa = importlib.util.find_spec("flash_attn") is not None
print(f"torch {torch.__version__} (CUDA {torch.version.cuda}, GPU={torch.cuda.is_available()}) | "
      f"transformers {transformers.__version__} | peft {peft.__version__} | flash_attn: {'sim' if fa else 'NÃO'}")
PY

if [[ "${SKIP_TRAIN}" != "1" ]]; then
    echo "=== [1/2] Treino curto: ${MAX_STEPS} passos (${CONFIG}) ==="
    T0=$(date +%s)
    "${PYTHON_BIN}" -u scripts/gvqa/train.py \
      --config "${CONFIG}" \
      --output-dir "${TRAIN_DIR}" \
      --max-steps "${MAX_STEPS}"
    echo "Treino levou $(( $(date +%s) - T0 )) s"
fi

[[ -d "${ADAPTER_PATH}" ]] || { echo "erro: adapter não encontrado em ${ADAPTER_PATH}" >&2; exit 2; }

echo "=== [2/2] Inferência em ${N_IMAGES} NF-es reais (HF + adapter ${ADAPTER_PATH}) ==="
EXTRA_ARGS=()
[[ "${PREFER_URL}" == "1" ]] && EXTRA_ARGS+=(--prefer-url)
T0=$(date +%s)
"${PYTHON_BIN}" -u scripts/gvqa/predict_real_ceap.py \
  --model "${BASE_MODEL}" \
  --adapter-path "${ADAPTER_PATH}" \
  --model-version "smoke_${SLURM_JOB_ID:-local}" \
  --backend hf \
  --csv "${CSV_PATH}" \
  --limit "${N_IMAGES}" \
  --batch-size 4 \
  --download-workers 4 \
  --image-format jpg \
  --render-overlays "${N_IMAGES}" \
  --enable-qa-fallback \
  --out-dir "${PRED_DIR}" \
  "${EXTRA_ARGS[@]}"
echo "Inferência levou $(( $(date +%s) - T0 )) s"

echo "=== Resultado ==="
echo "Adapter:      ${ADAPTER_PATH}"
echo "Predições:    ${PRED_DIR}"
echo "Overlays:     ${PRED_DIR}/overlays"
ls -1 "${PRED_DIR}/overlays" 2>/dev/null || echo "[aviso] nenhum overlay gerado (veja erros de download/render acima)"
echo "Fim: $(date -Iseconds)"
