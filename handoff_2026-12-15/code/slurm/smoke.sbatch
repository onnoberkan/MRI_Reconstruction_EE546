#!/bin/bash
#SBATCH --job-name=knee-smoke
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=v100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/smoke-%j.out
source "${PILOT_ROOT:-$SLURM_SUBMIT_DIR}/slurm/common.sh"
nvidia-smi
srun "$PILOT_PYTHON" smoke.py --data-dir "$PILOT_DATA" --device cuda \
    --output-dir "$PILOT_RUNS/smoke-$SLURM_JOB_ID" --steps 30 \
    --cascades "${PILOT_CASCADES:-2}" --unet-width "${PILOT_UNET_WIDTH:-8}"
