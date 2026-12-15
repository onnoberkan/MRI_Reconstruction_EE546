#!/bin/bash
#SBATCH --job-name=knee-prepare
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/prepare-%j.out
source "${PILOT_ROOT:-$SLURM_SUBMIT_DIR}/slurm/common.sh"
srun "$PILOT_PYTHON" prepare.py --input "${PILOT_RAW:-$PILOT_ROOT/data/raw}" \
    --output-dir "$PILOT_DATA" --slices "${PILOT_SLICES:-24}" --acceleration 4 \
    --acs-lines 24 --seed 0 --readout-layout "${PILOT_READOUT_LAYOUT:-auto}" --skip-existing
