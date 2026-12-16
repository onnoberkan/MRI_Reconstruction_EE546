# Stanford k-space RBF capacity study: 15k updates on A40s

This configuration runs **only the VN-style RBF models**, at ~1M/~10M/~20M,
using the same Stanford cache, volume split, masks, sensitivity maps and RSS
MSE objective. All three use k-space optimization. The existing VNU-k results
are reused; no U-Net jobs and no smoke/preflight jobs are launched.

The optimization state and data-consistency update stay in coil k-space:

    k[t+1] = k[t] - eta[t] M(k[t] - y) - E g[t](R k[t])

Here R sensitivity-combines inverse FFTs, E sensitivity-expands and Fourier
transforms, and g is the RBF regularizer below. The learned spatial filters
still act on the reduced complex image, as in the VNU-k controls. Keeping a
k-space state does not remove those FFTs or turn the filters into frequency
domain convolutions. This is the VN-style RBF regularizer in the shared
k-space architecture, rather than an exact reproduction of image-state VN.

## GPU allocation

The launcher uses the supplied availability snapshot:

| Model | GPU | Node | Partition | Wall limit |
| --- | --- | --- | --- | --- |
| RBF ~20M | A40, dedicated | a04-06 | gpu | 2 hours |
| RBF ~10M | A40, dedicated | b11-09 | debug | 59 minutes per segment |
| RBF ~1M | A40, dedicated | b11-09 | debug | 59 minutes per segment |

All three jobs are submitted immediately, without array throttling or dependencies.
Slurm assigns distinct GPUs to the two jobs on b11-09. The P100s are not needed
for these three runs. Each allocation requests four CPUs and 32 GB host RAM.

CARC documents a one-hour maximum for debug jobs. An unfinished debug run can
submit **one** continuation, restoring the same checkpoint, optimizer and data
order. Continuations are submitted only after the first allocation finishes,
so dependent jobs do not fill the pending-job quota. All work shares an absolute
two-hour deadline measured from submission. Queueing consumes that budget.
Manual cancellation does not trigger a continuation.

[CARC job limits](https://www.carc.usc.edu/user-guides/hpc-systems/using-our-hpc-systems/running-jobs)

## What is optimized

- Exactly 15,000 updates per RBF model, with no automatic smoke/preflight phase.
- All runs execute concurrently on A40s; no existing experiment is cancelled.
- RBF filter chunks increase from 16 to 64 to reduce Python/kernel-launch overhead.
- On Ampere GPUs with Triton available, torch.compile fuses the Gaussian-basis
  evaluation and reduction. It retains all 31 Gaussian nodes; there is no basis
  truncation or change to the mathematical regularizer. Compilation occurs on
  actual training/evaluation calls, not in a separate test run.
- Training and validation sections are cached in host RAM once per segment,
  reducing repeated HDF5/shared-filesystem reads. DataLoader workers are zero
  with this cache. Each process needs several GB of host RAM for the Stanford cache.
- FP32/complex64, no AMP, TF32 disabled, unchanged image size, filter counts,
  cascades, masks, loss, learning rate and validation grid (every 500 updates).
- Time-slice boundaries do not add extra validation-selection candidates.
- First-update timings are printed immediately. All allocation metadata and
  resumes are appended to segments.jsonl. Interrupted budgets stay incomplete.

The A40 compiler path is optional: use --no-compile-rbf when creating a new plan
if the CARC environment lacks a working Inductor/Triton installation. If Triton
is absent, eager execution is selected automatically. CUDA compilation/runtime
errors are reported rather than hidden. GPU performance has not been measured
locally; compilation speedups and completion within two hours are **not guaranteed**.

At 15,000 updates, even a raw update average of 0.48 seconds consumes the entire
two hours before validation, evaluation, compilation, loading or queueing. The
~20M RBF has 35,958 full-resolution filter pairs per stage, so it may exceed this
budget. The launcher checkpoints/continues within the deadline; it never labels
a shorter or smaller run as a completed 15k experiment.

## Matched model sizes

| Nominal budget | RBF parameters | VNU-k parameters | RBF filters/stage |
| --- | ---: | ---: | ---: |
| ~1M | 969,698 | 969,798 | 1,776 |
| ~10M | 10,241,324 | 10,241,094 | 18,757 |
| ~20M | 19,633,070 | 19,633,254 | 35,958 |

All counts include both untied cascades and both DC scalars. RBF parameters
match actual U-Net counts to within 230 parameters. The regularizer is

    g(x) = (1/F) sum_i K_i^T phi_i(K_i x)
    phi_i(z) = sum_j a[i,j] exp(-(z-mu[j])^2 / (2*sigma^2))

Each filter pair is 11x11, with 31 learned Gaussian coefficients. Analysis and
synthesis use the same filters. Filters are projected to zero spatial mean
and joint L2 norm at most one after Adam updates. The 31-node range [-1,1],
filter averaging and 0.04*centers activation initialization follow the authors'
normalization-adapted released settings. Zero padding supplies an exact finite-grid
adjoint. These are explicit adaptations of the original VN formulation.

## Reusing the existing VNU-k checkpoints fairly

The earlier U-Net runs trained for 20,000 updates. The verifier recomputes
validation selection using only candidates at or before update 15,000, and
requires every archived train/validation/test evaluation to use that checkpoint.
The supplied archive passes this check:

| VNU-k size | Best checkpoint within 15k | Original source training budget |
| --- | ---: | ---: |
| ~1M | 11,500 | 20,000 |
| ~10M | 5,000 | 20,000 |
| ~20M | 4,000 | 20,000 |

Thus those saved outputs can represent selection from a common 15k window.
The source compute cost remains 20k and is reported separately. This is not a
claim of matched training wall time. If an archived checkpoint is not the best
within the shorter window, the verifier stops and requests the correct export.
No existing U-Net weights or results are overwritten.

## Copy from your Mac

Use a new remote directory: changed sources and budgets cannot resume old plans.

```bash
rsync -av --exclude='__pycache__' --exclude='runs' --exclude='logs' \
  --exclude='compiler_cache' --exclude='triton_cache' \
  '/Users/apple/Desktop/USC/Classes/EE 546/stanford_knee_pilot/vn_rbf_study/' \
  berkan@hpc-transfer1.usc.edu:/scratch1/berkan/stanford_knee_vn_rbf_15k/
```

## Run on CARC

Use the same working Python/module environment as your completed jobs:

```bash
cd /scratch1/berkan/stanford_knee_vn_rbf_15k
export PILOT_ROOT="$PWD"
export PILOT_PYTHON=/scratch1/berkan/stanford_knee_pilot/.venv/bin/python
export PILOT_DATA=/scratch1/berkan/stanford_knee_pilot/data/cache
export CAPACITY_SPLIT=/scratch1/berkan/stanford_knee_pilot/data/split_19vol_seed546.json
export CARC_ACCOUNT=read_1763

"$PILOT_PYTHON" launch_15k.py --submit
```

This creates a fresh three-run k-space plan, verifies the archived VNU-k controls,
then submits all three A40 allocations. It does not run smoke tests. Omit
--submit to inspect the plan and exact allocation commands first; a later
--submit reuses the verified plan. A recorded submission is never silently
submitted again. Job IDs, errors, continuations and completion events appear
in runs/stanford_rbf_kspace_15k_seed0/execution.jsonl and logs/15k-*.out.

If the source U-Net plan lives elsewhere, add --reference-plan /path/to/plan.json.
Source/data/configuration checks remain enabled; they do not train any model.

## Collect the comparison

After all three RBF budgets and evaluations complete:

```bash
"$PILOT_PYTHON" capacity_sweep.py summarize \
  --plan runs/stanford_rbf_kspace_15k_seed0/plan.json \
  --reference-plan /scratch1/berkan/stanford_knee_pilot/runs/capacity_fastmri_seed0/plan.json
```

The summary rejects incomplete RBF budgets, mismatched data/splits/models and
incorrect checkpoint selection. Outputs include capacity_metrics.csv,
per_volume.csv, paired_differences.csv, summary.json and capacity_curves.png.
Both source training counts and the common comparison window are retained.
An unfinished run requires an explicit later extension; it is not a valid full
15k comparison. Do not rerun the deadline launcher into an existing submission.

## Local verification

Local mathematical and orchestration checks are documented in VALIDATION.md.
They use CPU/generated fixtures only. They are not part of the CARC run commands.
No native GPU smoke tests or CARC submissions were performed while preparing
this version. Sources: [VN](https://arxiv.org/abs/1704.00447),
[VN released code](https://github.com/VLOGroup/mri-variationalnetwork), and
[E2E-VarNet ablation](https://arxiv.org/html/2004.06688v2).
