# Local CNN capacity sweep

This extends the report's `local` refiner: ten ordinary 3x3 convolutions,
nine LeakyReLU activations, no normalization/dropout, and a 21x21 refiner
receptive field away from boundaries. Only hidden-channel width changes.
The complete reconstruction still mixes spatial information through its
Fourier/sensitivity operations and input-derived normalization.

The default sweep adds 5M/10M/20M **total trainable parameters**, counting both
untied cascades and their DC scalars. For CNN width `w` and `T` cascades,
the exact count is `T * (72*w*w + 45*w + 3)`.

| Target | CNN width | Actual parameters, two cascades |
| --- | ---: | ---: |
| Historical pilot baseline | 82 | 975,642 |
| Optional fresh ~1M baseline | 83 | 999,492 |
| 5M | 186 | 4,998,570 |
| 10M | 263 | 9,984,012 |
| 20M | 372 | 19,960,782 |

The optional nearest-1M baseline has one more channel than the historical model;
keep their labels distinct. The historical checkpoint/configuration remains
loadable. Explicit CNN widths bypass the legacy U-Net-based width matcher and
its width-512 ceiling. No existing pilot or U-Net results are reused as new runs.

The protocol matches the completed U-Net sweeps: two cascades, 20,000 updates,
Adam at 0.0003, batch one, FP32/complex64, clipping at 1, initialization seed 0,
example-order seed 546, no augmentation, the same cached masks/maps and 11/4/4
volume split, validation every 500 updates, and minimum validation mean-volume
NMSE checkpoint selection. Each run first performs six native-shape preflight
updates in a separate process. Completed training is followed by full selected
train/validation/test evaluation at the same `best.pt`.

Equal update counts and approximately matched parameters do not match compute.
Native 320x320 feasibility and runtime for these wider CNNs must be established
by their preflight on CARC; small CPU fixtures cannot establish V100 feasibility.
The existing six-hour allocation / five-hour training limit is retained.
Incomplete budgets are saved for explicit resumption and are not scored as complete.

## 1. Copy code from the Mac to a separate CARC directory

Existing plans freeze source hashes. Use a separate code directory so the
completed U-Net studies retain their original remote code and resume behavior.
The new directory shares the existing data and Python environment.

Run on the Mac:

```bash
cd '/Users/apple/Desktop/USC/Classes/EE 546/stanford_knee_pilot'
rsync -avR \
  models.py train.py capacity_sweep.py evaluate.py fastmri_refiner.py \
  physics.py data.py runtime.py requirements.txt LOCAL_CNN_CAPACITY.md \
  slurm/common.sh slurm/capacity.sbatch slurm/submit_capacity.sh \
  berkan@hpc-transfer1.usc.edu:/scratch1/berkan/stanford_knee_local_capacity/
```

## 2. Submit on CARC

Run in your usual working CARC shell/module environment:

```bash
cd /scratch1/berkan/stanford_knee_local_capacity
export PILOT_ROOT="$PWD"
export PILOT_PYTHON=/scratch1/berkan/stanford_knee_pilot/.venv/bin/python
export PILOT_DATA=/scratch1/berkan/stanford_knee_pilot/data/cache
export CAPACITY_SPLIT=/scratch1/berkan/stanford_knee_pilot/data/split_19vol_seed546.json
export CARC_ACCOUNT=read_1763
export CAPACITY_PLAN="$PWD/runs/capacity_local_seed0/plan.json"
export CAPACITY_CONCURRENT=1

bash slurm/submit_capacity.sh local --submit
```

Array indices 0/1/2 mean 5M/10M/20M. Each task automatically runs preflight
before training and evaluation. Logs are `logs/capacity-<jobid>_<index>.out`.
No jobs are submitted by creating or testing this code locally.

To include the fresh ~1M run, replace the submission line above with:

```bash
bash slurm/submit_capacity.sh local --submit --budgets 1 5 10 20
```

That alternative has indices 0/1/2/3 = 1M/5M/10M/20M. Choose the budget list
before creating the plan; do not invoke the helper twice into the same plan.
For three initialization seeds, append `--seeds 0 1 2` and use a new plan path.
Indices are ordered by seed, then budget. The example order and masks stay fixed.

Omit `--submit` to freeze and inspect the plan without submitting. Then use
the exact `sbatch` command it prints; the helper has already created the plan.

## 3. Optional preflight-only check and resumption

If you planned without submission, you can first check only the largest default
model (index 2), using the environment above:

```bash
CAPACITY_SMOKE_ONLY=1 sbatch --array=2 --export=ALL slurm/capacity.sbatch
```

After it passes, submit the printed full-array command. Normal training reuses
the saved preflight. If you chose four budgets, the largest model is index 3.
Avoid a simultaneous full-array task and preflight-only task for the same index.

If a training run stops before 20,000 updates, resume only that array index
with its original frozen plan, for example the largest default model:

```bash
CAPACITY_RESUME=1 sbatch --array=2 --export=ALL slurm/capacity.sbatch
```

The existing runner also finishes missing evaluations for an already-complete
training budget. A nonempty partial evaluation directory without `summary.json`
must be moved aside deliberately before resuming; outputs are not overwritten.

## 4. Summarize and retrieve

After every task finishes, on CARC:

```bash
"$PILOT_PYTHON" capacity_sweep.py summarize --plan "$CAPACITY_PLAN"
```

This creates `comparison/capacity_metrics.csv`, `per_volume.csv`, `summary.json`
and `capacity_curves.png`. Each model directory also contains its protocol,
environment, learning history, training summary, and `eval_train/`, `eval_val/`,
`eval_test/` CSVs, JSON summaries and PNG previews. Keep checkpoints on CARC.

On the Mac:

```bash
cd '/Users/apple/Desktop/USC/Classes/EE 546/stanford_knee_pilot'
mkdir -p carc_local_capacity_20261215/runs carc_local_capacity_20261215/logs
rsync -av --exclude='*.pt' --exclude='*.part' \
  berkan@hpc-transfer1.usc.edu:/scratch1/berkan/stanford_knee_local_capacity/runs/capacity_local_seed0/ \
  carc_local_capacity_20261215/runs/capacity_local_seed0/
rsync -av \
  berkan@hpc-transfer1.usc.edu:/scratch1/berkan/stanford_knee_local_capacity/logs/ \
  carc_local_capacity_20261215/logs/
```

## Local verification

Use a Python environment containing the project dependencies:

```bash
python -m unittest discover -s tests -v
python tests/capacity_integration_check.py --family local
python tests/capacity_integration_check.py
bash -n slurm/submit_capacity.sh
```

The integration checks use generated 32x32 fixtures, two tiny budgets and three
updates. They exercise planning, preflight, interrupted/resumed training,
checkpoint reconstruction, fixed-checkpoint all-split evaluation, and summary
generation. They do not train on Stanford data or establish GPU performance.

Verified locally December 15, 2026 with PyTorch 2.9.0 on CPU: all 25 unit tests
passed; both the local-CNN and fastMRI capacity integration checks passed;
the largest local CNN passed finite forward/backward on a 32x32 fixture;
shell syntax and a mocked three-task Slurm submission passed. Historical
local/dilated/U-Net seeded parameters match the archived implementation exactly.
No CARC connection, submission, or native-resolution GPU run was performed.
