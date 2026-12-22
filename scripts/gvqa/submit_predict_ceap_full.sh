#!/bin/bash
# Envia a inferência na base inteira de NF-e/DANFE do CEAP dividida em vários jobs (array do Slurm)
# e um job final que consolida o resumo de todos os shards.
#
#   bash scripts/gvqa/submit_predict_ceap_full.sh                 # 32 shards, até 4 GPUs ao mesmo tempo
#   NUM_SHARDS=64 MAX_PARALLEL=8 bash scripts/gvqa/submit_predict_ceap_full.sh
#
# Saída: ${OUT_DIR}/lotes/shard_XXX/predictions_NNNNN.jsonl (LOTE_SIZE registros por arquivo),
#        failed_downloads.jsonl, validation_summary.* e label_studio_tasks.json por shard,
#        e ${OUT_DIR}/validation_summary.* consolidado.
# Reenviar um shard que falhou (retoma de onde parou, sem refazer o que já foi gravado):
#   NUM_SHARDS=32 sbatch --array=7 scripts/gvqa/slurm_predict_ceap.sh
set -euo pipefail

cd "$(dirname "$0")/../.."

# Um shell com o env conda ativo é herdado pelo job; o slurm_predict_ceap.sh já trata, mas evita surpresa.
if [[ -n "${CONDA_DEFAULT_ENV:-}" && "${CONDA_DEFAULT_ENV}" != "base" ]]; then
    echo "[aviso] env conda '${CONDA_DEFAULT_ENV}' ativo neste shell; o job usa o python dele."
fi

NUM_SHARDS="${NUM_SHARDS:-32}"
MAX_PARALLEL="${MAX_PARALLEL:-4}"
export NUM_SHARDS
export CLASSES="${CLASSES:-nfe}"
export LOTE_SIZE="${LOTE_SIZE:-1000}"

ARRAY_JOB=$(sbatch --parsable --array="0-$((NUM_SHARDS - 1))%${MAX_PARALLEL}" --export=ALL \
    scripts/gvqa/slurm_predict_ceap.sh)
echo "Array de inferência: ${ARRAY_JOB} (${NUM_SHARDS} shards, até ${MAX_PARALLEL} ao mesmo tempo)"

SUMMARY_JOB=$(sbatch --parsable --dependency="afterany:${ARRAY_JOB}" --time=01:00:00 \
    --job-name=qwen25vl-predict-resumo --export=ALL,SUMMARIZE_ONLY=1 \
    scripts/gvqa/slurm_predict_ceap.sh)
echo "Resumo consolidado: ${SUMMARY_JOB} (roda quando o array terminar)"
echo "Acompanhar: squeue -u \$USER ; ls ${OUT_DIR:-/datasets/Images/nfe_sinteticas_gvqa/preds_ceap_reais}/lotes"
