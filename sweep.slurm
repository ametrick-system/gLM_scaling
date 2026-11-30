#!/bin/bash
#SBATCH --job-name=glm-isoflop
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=logs/%A_%a.out
#SBATCH --error=logs/%A_%a.err
#SBATCH --mail-type=END,FAIL,TIME_LIMIT_80

set -uo pipefail

GLM_ROOT="${GLM_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "${GLM_ROOT}" || { echo "ABORT: cannot cd to ${GLM_ROOT}" >&2; exit 1; }
GRID="${GRID:-runs/grid.jsonl}"
CORPUS_ROOT="${CORPUS_ROOT:-$HOME/palmer_scratch/gLM_scaling/data/corpora}"
RUN_ROOT="${RUN_ROOT:-runs/sweep}"
for need in design.py train.py "${GRID}"; do
  [[ -f "${need}" ]] || { echo "ABORT: ${need} not found under ${GLM_ROOT} -- submit from the repo root" >&2; exit 1; }
done

module load miniconda
set +u; conda activate glm; set -u

GLM_EXPECT_TORCH="${GLM_EXPECT_TORCH:-2.11.0+cu128}"
GOT_TORCH="$(python -c 'import torch; print(torch.__version__)' 2>/dev/null || echo MISSING)"
[[ "${GOT_TORCH}" == "${GLM_EXPECT_TORCH}" ]] || {
  echo "ABORT: torch ${GOT_TORCH}, expected ${GLM_EXPECT_TORCH} (wrong stack or it changed)." >&2
  echo "       re-pin deliberately: GLM_EXPECT_TORCH=${GOT_TORCH} sbatch ... sweep.slurm" >&2
  exit 1; }

export TORCHINDUCTOR_CACHE_DIR="${TMPDIR:-/tmp}/glm_inductor_${SLURM_ARRAY_JOB_ID:-$$}_${SLURM_ARRAY_TASK_ID:-0}"
mkdir -p "${TORCHINDUCTOR_CACHE_DIR}"

# split up larger models into separate array submissions
if [[ -n "${GLM_LINES:-}" ]]; then
  LINES=""
  for tok in ${GLM_LINES//,/ }; do
    if [[ "${tok}" == *-* ]]; then LINES+=" $(seq "${tok%-*}" "${tok#*-}")"; else LINES+=" ${tok}"; fi
  done
else
  LINES="${SLURM_ARRAY_TASK_ID:?submit as an array (sbatch --array=...) OR set GLM_LINES=0-14 for a serial batch}"
fi
echo "[batch] lines:${LINES}"

export GLM_NODE="$(hostname)"
GOT_GPU="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || echo unknown)"
export GLM_GPU="${GOT_GPU}"
export GLM_SLURM_JOB="${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-na}}_${SLURM_ARRAY_TASK_ID:-na}"

rc=0
for LINE in ${LINES}; do
  read -r SPREAD SIZE_INDEX LR < <(GRID="${GRID}" LINE="${LINE}" python - <<'PY'
import json, os, sys
sys.path.insert(0, os.getcwd())
import design
d = json.loads(open(os.environ["GRID"]).read().splitlines()[int(os.environ["LINE"])])
print(d["spread"], d["size_index"], f'{design.lr_for(d["n_non_embedding"]):.6e}')
PY
)
  [[ "${LR}" =~ ^[0-9.eE+-]+$ ]] || { echo "SKIP line ${LINE}: LR='${LR}' not numeric -- design.lr_for failed" >&2; rc=1; continue; }

  SAVE_CKPT=""; [[ "${SIZE_INDEX}" == "2" ]] && SAVE_CKPT="--save-ckpt"

  echo "[run] line=${LINE} spread=${SPREAD} size_index=${SIZE_INDEX} lr=${LR}"
  python train.py \
    --config "${GRID}" \
    --line "${LINE}" \
    --train-bin "${CORPUS_ROOT}/${SPREAD}.bin" \
    --val-bin   "${CORPUS_ROOT}/val.bin" \
    --out-dir   "${RUN_ROOT}" \
    --lr "${LR}" \
    --micro-batch 16 \
    --tokens-per-step 262144 \
    --compile \
    --device cuda \
    --dtype bfloat16 \
    ${SAVE_CKPT} || { echo "FAILED line ${LINE} (continuing batch)" >&2; rc=1; }
done
exit ${rc}
