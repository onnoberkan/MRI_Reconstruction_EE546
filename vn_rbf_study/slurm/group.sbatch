#!/bin/bash
set -euo pipefail
source "${PILOT_ROOT:-$SLURM_SUBMIT_DIR}/slurm/common.sh"
# Allocation/model mapping and legal wall time are supplied by launch_15k.py.
exec srun "$PILOT_PYTHON" launch_15k.py --execute "$1" "$2" "$3" "$4"
