#!/bin/bash
#SBATCH --job-name=knee-dilated
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=v100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --signal=USR1@120
#SBATCH --output=logs/dilated-%j.out
source "${PILOT_ROOT:-$SLURM_SUBMIT_DIR}/slurm/common.sh"
train_model dilated
