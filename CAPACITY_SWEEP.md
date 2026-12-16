# Stanford knee U-Net capacity experiments

The same runner also supports `--family local` for the ten-layer local CNN.
See [LOCAL_CNN_CAPACITY.md](LOCAL_CNN_CAPACITY.md) for budgets, verification,
and commands using a separate CARC code directory and the existing cached data.

Added December 15, 2026. These scripts extend the completed seed-0 Stanford
pilot. No CARC jobs have been submitted by preparing these files.

## Study design

The requested 5M, 10M and 20M budgets mean **total trainable parameters across
the reconstruction network**, including every untied refiner and DC scalar.
They do not mean parameters per cascade. Integer channel widths give the
following nearest budgets for two cascades:

| Family | Target | Base width | Actual parameters |
| --- | ---: | ---: | ---: |
| Original pilot U-Net | existing ~1M | 8 | 982,150 |
| Original pilot U-Net | 5M | 18 | 4,967,070 |
| Original pilot U-Net | 10M | 26 | 10,360,798 |
| Original pilot U-Net | 20M | 36 | 19,860,198 |
| fastMRI-style U-Net | new ~1M bridge | 8 | 969,798 |
| fastMRI-style U-Net | 5M | 18 | 4,908,678 |
| fastMRI-style U-Net | 10M | 26 | 10,241,094 |
| fastMRI-style U-Net | 20M | 36 | 19,633,254 |

**Primary sweep (`fastmri`):** four sizes of the same normalized U-Net family.
The new ~1M bridge is needed because normalization and learned upsampling change
the architecture relative to the completed pilot. Compare capacity within this
family. A comparison of its ~1M bridge to the old ~1M U-Net measures a bundle of
architectural changes, not increased size.

**Original-architecture sweep (`pilot`):** widen the exact existing `SmallUNet`
to 5M/10M/20M. This is the direct capacity extension of the completed ~1M result.
Its default plan omits that already-completed run. Add `--budgets 1 5 10 20`
to rerun a fresh baseline in the new study if desired. The old run is never
overwritten or silently added to a different architecture family's curve.

The plan freezes two cascades, four pooling levels, 20,000 updates, Adam at
0.0003, FP32/complex64, batch one, clipping at 1, no augmentation, fixed masks
and ACS maps, data-order seed 546, validation every 500 updates and selection by
minimum validation mean-volume NMSE. Only width changes within each family.
Defaults use training seed 0. `--seeds 0 1 2` creates three initialization runs
per budget with the same example order and masks.

The original 19-volume, 11/4/4 split and 24 cached sections/volume are reused.
The run checks the original recorded cache metadata fingerprint before execution:
`f936b0aa3129a0da032cb45794c1ca4f76e4a9068ffacb9b64104d11ccf5538c`.
This checks protocol/source metadata, not a new bytewise hash of all tensors.
Changing the cohort/preprocessing requires an intentional new plan and its
correct `--data-fingerprint`; the default does not silently accept new data.

Equal parameters/updates do not imply equal training compute or equally tuned
optimization. Keep capacity curves separate by family and cascade count.

## How the new refiner approaches E2E-VarNet

`fastmri_refiner.py` follows the public fastMRI U-Net/NormUnet architectural recipe:

- Two real/imaginary input and output channels.
- Four encoder levels, two 3x3 convolutions per block, doubling feature width
  after each 2x average-pooling stage; a 16-times-base-width bottleneck.
- Instance normalization (without affine parameters) and LeakyReLU with slope 0.2.
- Learned 2x2 stride-2 transpose convolutions in the decoder, concatenated
  encoder skips, and two-convolution decoder blocks.
- Per-example, separate real/imaginary input mean/std normalization, reversed
  at the output; centered padding/unpadding to multiples of 16. A std floor
  prevents NaNs on constant inputs. Dropout is zero.

With **12** cascades and base width **18**, this refiner family has **29,452,068**
parameters including DC scalars, close to the paper's reported 29.5M refinement
network. The requested primary capacity sweep keeps **two** cascades to isolate
width from reconstruction depth and retain the pilot comparison. Consequently,
its largest individual U-Nets are wider than a width-18 paper-reference U-Net.

This is not a full E2E-VarNet reproduction. It retains the pilot's fixed ACS maps,
bounded DC coefficients, RSS MSE loss, Stanford split and update budget. E2E-VarNet
adds a learned sensitivity estimator and uses 12 cascades and SSIM supervision.
The pilot's small-final-layer initialization is retained; the new refiner also
restores input-channel means, so its entire initial correction need not be small.
The first cascade's DC scalar remains inactive because its initial state is y;
it is counted consistently in every model.

The fastMRI source inspected on December 15, 2026 is the public `main` version,
not a verified original 2020 as-run snapshot. This project implements its
architectural recipe locally and does not require the fastmri package:

- [U-Net implementation](https://github.com/facebookresearch/fastMRI/blob/main/fastmri/models/unet.py)
- [NormUnet and VarNet](https://github.com/facebookresearch/fastMRI/blob/main/fastmri/models/varnet.py)
- [E2E-VarNet paper](https://arxiv.org/abs/2004.06688)

## Copy the changed code from the Mac

Run from the Mac. These commands copy only experiment code, tests and docs.
They do not copy data, historical result folders, `.git`, or virtual environments.

```bash
cd '/Users/apple/Desktop/USC/Classes/EE 546/stanford_knee_pilot'
rsync -av models.py fastmri_refiner.py train.py evaluate.py capacity_sweep.py CAPACITY_SWEEP.md \
  berkan@hpc-transfer1.usc.edu:/scratch1/berkan/stanford_knee_pilot/
rsync -av slurm/capacity.sbatch slurm/submit_capacity.sh \
  berkan@hpc-transfer1.usc.edu:/scratch1/berkan/stanford_knee_pilot/slurm/
rsync -av tests/test_capacity.py tests/capacity_integration_check.py \
  berkan@hpc-transfer1.usc.edu:/scratch1/berkan/stanford_knee_pilot/tests/
```

These files use the existing `data.py`, `physics.py`, `runtime.py`, `prepare.py`,
`make_split.py` and `slurm/common.sh` already on CARC. Ensure those remain the
current working pilot versions. The frozen plan records hashes of executed
source files; changing those after planning causes execution to stop. Use a new
study plan after a deliberate implementation change.

## Plan and submit on CARC

Run on CARC from the project root. The helper explicitly chooses the actual
19-volume split rather than the old wrapper's `data/split.json` default.

```bash
cd /scratch1/berkan/stanford_knee_pilot
export PILOT_ROOT="$PWD"
export PILOT_PYTHON="$PWD/.venv/bin/python"
export PILOT_DATA="$PWD/data/cache"
export CARC_ACCOUNT=read_1763

# Primary sweep: new ~1M baseline, then ~5M, ~10M and ~20M.
bash slurm/submit_capacity.sh fastmri --submit

# Direct extension of the original U-Net: ~5M, ~10M and ~20M.
bash slurm/submit_capacity.sh pilot --submit
```

Each command creates a separate, non-overwriting plan under
`runs/capacity_fastmri_seed0/` or `runs/capacity_pilot_seed0/`. Within a family,
array indices increase with budget: fastmri 0/1/2/3 = 1M/5M/10M/20M;
pilot 0/1/2 = 5M/10M/20M. The default `%1` runs one array task at a time;
`export CAPACITY_CONCURRENT=2` allows two simultaneous tasks.

For plan inspection without submission, omit `--submit`:

```bash
bash slurm/submit_capacity.sh fastmri
```

It prints the exact follow-up `sbatch` command. The plan has already been saved;
use that printed command, not a second planning invocation into the same path.
For a new seed/configuration, choose a new plan destination:

```bash
CAPACITY_PLAN="$PWD/runs/capacity_fastmri_seeds012/plan.json" \
  bash slurm/submit_capacity.sh fastmri --submit --seeds 0 1 2
```

Explicit `CAPACITY_PLAN` takes precedence over the family default, so unset it
before planning another family unless deliberately assigning a new destination.
Do not reuse existing plan paths or completed pilot directories.

The Slurm template requests account `read_1763`, one V100, four CPU cores,
32 GB host RAM and six hours. Each run allows five training hours, leaving
headroom for initialization and evaluation. No native-size V100 memory/timing
claims are made before running the included preflight. Larger models may need
resumption to complete the common budget; an interrupted/incomplete run is not
automatically scored as a complete experiment.

## What an array task does

1. Verifies the frozen source hashes, data fingerprint and disjoint split.
2. Runs six finite forward/backward/Adam checks on one actual cached **training**
   section with the exact width/cascades and the deterministic training backend.
   Records warmed update timing and peak allocated memory under `preflight/`.
3. Starts a fresh model/optimizer/RNG process for 20,000 training updates.
4. If the budget completes, evaluates the **same validation-selected best.pt**
   over the entire selected training, validation and test sets. This produces
   comparable fixed-checkpoint NMSE/SSIM, rather than a train/test gap inferred
   from changing-weight training snapshots.

Preflight is repeated per new task, outside the actual training run directory.
It does not train on validation/test sections or change the training RNG stream.
A failed preflight prevents training from starting. It checks execution, not
anatomical correctness, statistical quality or convergence.

Outputs retain the original `protocol.json`, `environment.json`, `history.csv`,
`best.pt`, `last.pt` and `training_summary.json`, plus `eval_train/`, `eval_val/`
and `eval_test/`. The source hashes and target/actual counts are in the parent
plan. Test results are exploratory on the already-inspected four volumes.

## Resume or run only preflight

For example, resume only fastmri task 3 (~20M) with the original immutable plan:

```bash
export CAPACITY_PLAN="$PWD/runs/capacity_fastmri_seed0/plan.json"
CAPACITY_RESUME=1 sbatch --array=3 --export=ALL slurm/capacity.sbatch
```

The runner checks the original run protocol and resumes `last.pt`. If training
already completed, it keeps that result and completes any missing evaluations.
Completed evaluation summaries are preserved. A partial nonempty evaluation
directory without its completion summary requires moving that partial directory
aside deliberately before resuming; the evaluator refuses to overwrite it.

To measure only native-size preflight for a new plan's largest task:

```bash
CAPACITY_SMOKE_ONLY=1 sbatch --array=3 --export=ALL slurm/capacity.sbatch
```

An existing preflight JSON is preserved and reused by normal training; explicitly
asking to repeat `--smoke-only` into it is refused. Early Slurm signals are forwarded
by the supervising runner so `train.py` can save a resumable checkpoint.

## Collect results

After all tasks in a plan finish:

```bash
.venv/bin/python capacity_sweep.py summarize \
  --plan runs/capacity_fastmri_seed0/plan.json
.venv/bin/python capacity_sweep.py summarize \
  --plan runs/capacity_pilot_seed0/plan.json
```

Each writes a new `comparison/` with capacity curves, `capacity_metrics.csv`,
`per_volume.csv` and `summary.json`. It rejects incomplete/mismatched budgets,
splits, models, seeds, fingerprints or checkpoint selections. The original
`summarize.py` is for the three-refiner pilot, not a capacity series.

The pilot-family table starts at 5M by default; compare its results with the
archived ~1M U-Net separately, using the same metric definitions and per-volume
pairing. Use the new fastmri ~1M bridge for the fastmri-family curve.

## Local verification

```bash
python -m unittest discover -s tests -v
python tests/capacity_integration_check.py
bash -n slurm/capacity.sbatch
bash -n slurm/submit_capacity.sh
```

The integration check uses generated 32x32 fixtures, tiny widths and three
updates; it exercises preparation, a two-budget frozen plan, preflight,
interruption/resumption, fixed-checkpoint all-split evaluation and aggregation.
It does not reproduce MRI training or establish native-size V100 feasibility.

Verification completed locally on December 15, 2026 (Python 3.12.2,
PyTorch 2.9.0 CPU): all **22 unit tests passed**; the new capacity integration
check and the original three-model integration check both passed. All Python
sources parse and all Slurm shell files pass `bash -n`. The submission helper
passed both its plan-only check and a mocked-sbatch submission check, without
contacting Slurm. The original three models retain identical state-dict keys,
seeded parameters and outputs versus the archived handoff implementation.
The largest new ~20M model passed finite forward/backward on a 32x32 fixture.
CARC submission and native-resolution GPU feasibility remain unverified locally.
