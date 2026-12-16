#!/bin/bash
# Run on CARC, from the experiment root. Default: plan and print the submission;
# append --submit to actually submit. Subsequent options go to the plan command.
set -euo pipefail
family="${1:-rbf}"
if [[ "$#" -gt 0 ]]; then shift; fi
case "$family" in pair|rbf|fastmri) ;; *) echo "Family must be pair, rbf or fastmri" >&2; exit 2;; esac
submit=0
if [[ "${1:-}" == --submit ]]; then submit=1; shift; fi
source "${PILOT_ROOT:-$PWD}/slurm/common.sh"
study_domain="${VN_STATE_DOMAIN:-kspace}"
export CAPACITY_PLAN="${CAPACITY_PLAN:-$PILOT_ROOT/runs/${family}_${study_domain}_15k_1_10_20_seed0/plan.json}"
# Prevent inherited pilot mode overrides from changing the advertised command.
export CAPACITY_RESUME=0
export CAPACITY_SMOKE_ONLY=0
mkdir -p logs
"$PILOT_PYTHON" capacity_sweep.py plan --family "$family" --state-domain "$study_domain" --data-dir "$PILOT_DATA" \
    --split-file "${CAPACITY_SPLIT:-$PILOT_ROOT/data/split_19vol_seed546.json}" \
    "$@" --output "$CAPACITY_PLAN"
count=$("$PILOT_PYTHON" -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["jobs"]))' "$CAPACITY_PLAN")
command=(sbatch --account="${CARC_ACCOUNT:-read_1763}" --export=ALL
         --array="0-$((count - 1))%${CAPACITY_CONCURRENT:-6}" slurm/capacity.sbatch)
if [[ "$submit" == 1 ]]; then
    "${command[@]}"
else
    printf 'Plan only. Submit this frozen plan with:\nexport CAPACITY_PLAN=%q\n' "$CAPACITY_PLAN"
    printf '%q ' "${command[@]}"
    printf '\n'
fi
