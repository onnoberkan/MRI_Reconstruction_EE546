#!/bin/bash
# Sourced by job scripts; run sbatch from the experiment root.
set -euo pipefail
export PILOT_ROOT="${PILOT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$PILOT_ROOT"
export PILOT_DATA="${PILOT_DATA:-$PILOT_ROOT/data/cache}"
export PILOT_SPLIT="${PILOT_SPLIT:-$PILOT_ROOT/data/split.json}"
export PILOT_RUNS="${PILOT_RUNS:-$PILOT_ROOT/runs}"
export PILOT_PYTHON="${PILOT_PYTHON:-$PILOT_ROOT/.venv/bin/python}"
export PILOT_CPU_THREADS="${PILOT_CPU_THREADS:-1}"
export OMP_NUM_THREADS="$PILOT_CPU_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export NUMEXPR_NUM_THREADS="$OMP_NUM_THREADS"
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1
if [[ ! -x "$PILOT_PYTHON" ]]; then
    echo "Python not found: $PILOT_PYTHON. Follow README.md or export PILOT_PYTHON." >&2
    exit 1
fi

train_model() {
    local model="$1"
    local run_dir="$PILOT_RUNS/${model}_seed${PILOT_SEED:-0}"
    local resume_args=()
    if [[ "${PILOT_RESUME:-0}" == 1 ]]; then
        resume_args=(--resume "$run_dir/last.pt")
    fi
    srun "$PILOT_PYTHON" train.py \
        --model "$model" --data-dir "$PILOT_DATA" --split-file "$PILOT_SPLIT" \
        --run-dir "$run_dir" --device cuda --workers 2 \
        --steps "${PILOT_STEPS:-5000}" --cascades "${PILOT_CASCADES:-2}" \
        --unet-width "${PILOT_UNET_WIDTH:-8}" --seed "${PILOT_SEED:-0}" \
        --lr "${PILOT_LR:-0.0003}" --max-hours "${PILOT_HOURS:-5}" \
        --validate-every "${PILOT_VALIDATE_EVERY:-500}" "${resume_args[@]}"
    if "$PILOT_PYTHON" -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["completed_budget"])' \
        "$run_dir/training_summary.json"; then
        srun "$PILOT_PYTHON" evaluate.py --checkpoint "$run_dir/best.pt" \
            --data-dir "$PILOT_DATA" --split test --device cuda
    else
        echo "Step budget incomplete. Checkpoint saved; resume before held-out evaluation."
    fi
}
