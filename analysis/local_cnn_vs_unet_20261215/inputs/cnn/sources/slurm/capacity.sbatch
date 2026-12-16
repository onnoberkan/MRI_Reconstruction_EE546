#!/bin/bash
#SBATCH --job-name=knee-capacity
#SBATCH --account=read_1763
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=v100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --signal=USR1@120
#SBATCH --output=logs/capacity-%A_%a.out
# Array range is supplied at submission, based on the frozen plan.
set -euo pipefail
source "${PILOT_ROOT:-$SLURM_SUBMIT_DIR}/slurm/common.sh"
: "${CAPACITY_PLAN:?Set CAPACITY_PLAN to the absolute frozen plan.json path}"
: "${SLURM_ARRAY_TASK_ID:?Submit with --array; see CAPACITY_SWEEP.md}"
args=(--plan "$CAPACITY_PLAN" --index "$SLURM_ARRAY_TASK_ID" --device cuda)
if [[ "${CAPACITY_RESUME:-0}" == 1 ]]; then
    args+=(--resume)
fi
if [[ "${CAPACITY_SMOKE_ONLY:-0}" == 1 ]]; then
    args+=(--smoke-only)
fi
# Use exec so srun directly launches Python. Slurm's early signal reaches the
# training step as in the original wrappers; train.py saves at its next check.
srun "$PILOT_PYTHON" capacity_sweep.py run "${args[@]}"
