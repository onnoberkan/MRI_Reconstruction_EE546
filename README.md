# Stanford knee: 24-hour architecture pilot

For the follow-up ~1M/5M/10M/20M U-Net width experiments and CARC job arrays,
see [CAPACITY_SWEEP.md](CAPACITY_SWEEP.md). It includes both the original U-Net
family and a normalized fastMRI-style family with a fresh ~1M bridge baseline.
For the corresponding local CNN capacity sweep and CARC commands, see
[LOCAL_CNN_CAPACITY.md](LOCAL_CNN_CAPACITY.md).

This folder compares three image refiners inside the **same two-cascade,
fixed-sensitivity, multi-coil k-space reconstruction**. It is a small controlled
study, not a reproduction of the original VN, E2E-VarNet, or HUMUS-Net results.

| Refiner | Convolutional context | Trainable parameters, default two cascades |
| --- | --- | ---: |
| `local` | Ten ordinary 3x3 convolutions; 21x21 receptive field | 975,642 |
| `dilated` | Same channels/layers/weights, different dilations; 353x353 bounding receptive field | 975,642 |
| `unet` | Four pooling levels, nearest-neighbor decoder, skip connections, base width 8 | 982,150 |

The U-Net parameter count differs by approximately 0.67%. Widths are selected
automatically when `--unet-width` changes. The dilated bounding field is not a
guarantee of uniform influence or good boundary behavior. No refiner uses spatial
normalization or dropout. The **whole reconstruction**, including Fourier
operations, sensitivity maps and shared input scaling, is not spatially local.

All models use FP32/complex64, the same fixed random 4x column masks including
24 ACS columns, the same fixed ACS-derived maps, and MSE on normalized RSS images.
Masks are fixed per section, including in training. The DC weight is constrained
to (0,2); this does not guarantee convergence of the full learned cascade.

## What is and is not verified

The local test environment has CPU PyTorch; CARC has not been accessed. See
`VALIDATION.md` for completed tests. No Stanford volume or GPU timing has been
verified here. The first-volume download, image inspection and V100 smoke test
below are required before allocating the full training budget.

The current mridata endpoint could not be reached by the research browsing tool.
The downloader uses its documented HTTP route, checks HTTP status/HDF5 contents,
retains resumable partial files, and does not turn HTML errors into training data.
If the first-volume download cannot be made to work within about an hour, do not
spend the full deadline debugging the data server.

## 1. Copy the folder to CARC

Run this on your **Mac**, replacing `YOUR_USC_USERNAME`:

```bash
rsync -av --exclude '.git' --exclude '__pycache__' --exclude '.venv' --exclude 'data' --exclude 'runs' \
  '/Users/apple/Desktop/USC/Classes/EE 546/stanford_knee_pilot/' \
  YOUR_USC_USERNAME@hpc-transfer1.usc.edu:/scratch1/YOUR_USC_USERNAME/stanford_knee_pilot/
ssh YOUR_USC_USERNAME@discovery.usc.edu
```

The rest of the commands run **on CARC** unless stated otherwise:

```bash
cd /scratch1/$USER/stanford_knee_pilot
export PILOT_ROOT="$PWD"
export CARC_ACCOUNT=YOUR_PROJECT_ACCOUNT
mkdir -p data/raw data/cache runs logs
```

`myaccount` lists your project accounts. Working data goes in scratch; preserve
finished code/results in your project storage before scratch cleanup.

## 2. Allocate one V100 and prepare Python

For interactive setup and the one-volume smoke test:

```bash
salloc --account="$CARC_ACCOUNT" --partition=gpu --ntasks=1 \
  --gpus-per-task=v100:1 --cpus-per-task=4 --mem=32G --time=01:00:00
```

CARC normally opens a compute-node shell. If you still have a login-node shell
after allocation, run `srun --pty bash -l` within that allocation. Do not run
conversion, overfitting, or training on a shared login node.

Use an existing working PyTorch environment if available. Otherwise:

```bash
cd /scratch1/$USER/stanford_knee_pilot
module load python/3.11.9
python3 -m venv .venv
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OMP_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
python -m pip install --upgrade pip
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

`python/3.11.9` is an example from CARC's guide. If unavailable, use
`module avail python` and choose Python 3.10–3.12. PyTorch is installed separately
so an existing CUDA/V100-compatible environment can be reused. The pinned CUDA
12.1 wheel is from PyTorch's published previous-version instructions. If the
driver cannot run it, use a CARC-supported compatible build rather than blindly
installing the newest CUDA package.

Check actual GPU memory and execute an actual CUDA kernel:

```bash
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
python -c 'import torch; print(torch.__version__, torch.version.cuda); print(torch.cuda.get_device_name(0)); print(torch.ones(8,device="cuda").square().sum().item()); print(torch.cuda.get_arch_list())'
python -m unittest discover -s tests -v
```

The CPU-memory column in a node availability listing is not GPU VRAM.

If an older copied script reports `OpenBLAS blas_thread_init: pthread_create
failed` while importing NumPy/SciPy, export the four limits above **before**
starting Python, then retry. The updated entry points also import `runtime.py`
before numerical libraries: it overrides inherited 32-thread BLAS settings and
defaults to one CPU thread. `PILOT_CPU_THREADS` explicitly changes that limit,
capped by `SLURM_CPUS_PER_TASK` when present. Torch uses the same count. This
does not change how many GPUs are allocated or modify system process limits.
Check that smoke/training runs in the allocated GPU compute-node shell; a Slurm
allocation existing elsewhere does not move an unrelated login shell onto a GPU.

## 3. Download just one volume

The UUID list comes from the MRAugment/HUMUS-Net dataset instructions. Start with
one file, not all twenty:

```bash
python download.py \
  --uuid 52c2fd53-d233-4444-8bfd-7c454240d314 \
  --output-dir data/raw
```

If compute-node internet access is unavailable, run the download from
`hpc-transfer1.usc.edu` using the same shared directory and Python environment.
Avoid leaving an allocated GPU idle during long transfers. Resume by issuing the
same command. An existing valid final `.h5` is skipped. `.download.json` records
the source URL, byte count and a locally computed SHA-256 (not a publisher hash).

The original mridata CLI documents an HTTP endpoint. The updated downloader uses
that endpoint by default. If you copied an earlier version whose HTTPS connection
times out, you can use that existing copy immediately with an explicit override:

```bash
python download.py --uuid 52c2fd53-d233-4444-8bfd-7c454240d314 \
  --output-dir data/raw --base-url http://mridata.org/download
```

A connect timeout on port 443 does not establish whether port 80 works or whether
the whole server is offline. If HTTP also times out, try the same command from a
CARC transfer node. A longer timeout or `--insecure` cannot fix an unreachable
server; `--insecure` only affects TLS certificate verification after connection.

The publisher CLI is another option, using a separate download environment if
necessary: `mridata download UUID`. It uses the same underlying server, so it
will not fix a server outage. The legacy site's `.zip` files are a different raw
format; **do not rename a legacy zip as `.h5`**. This converter accepts ISMRMRD
HDF5 or already converted complex `kspace[slice,coil,H,W]` HDF5.

## 4. Convert and inspect that volume

Inside the allocated compute-node shell:

```bash
source .venv/bin/activate
python prepare.py \
  --input data/raw/52c2fd53-d233-4444-8bfd-7c454240d314.h5 \
  --output-dir data/cache --slices 24 --acceleration 4 --acs-lines 24
python smoke.py --data-dir data/cache --output-dir runs/smoke-first --device cuda
```

The preparation output and adjacent `data/cache/UUID.json` identify the geometry:

- Native 3D k-space: inverse FFT along the fully acquired readout axis first;
  sections are spatial x locations with 2D k-space coordinates `(kz,ky)`.
- Header-sectional data: sections already correspond to spatial slices;
  transpose the grid to `(kx,ky)` so column masks remove phase encodes, not readout samples.
- Preconverted data: retain the source converter's section convention; the last
  axis must be the intended phase-encoding axis. Verify this if using outside conversions.

Legacy readout headers: some full-width Stanford exports leave `center_sample`
at zero. The default `--readout-layout auto` recognizes that case only when every
imaging row has exactly the encoded readout length and zero discard counts, then
uses direct full-row placement. The exact-volume reference reconstruction also
places full rows directly: [Stanford FSE example](https://gist.github.com/frankong/cae55ce8aa5be3a02f3c95a89ed6a569).
For an explicit compatibility override, add `--readout-layout full-row` to
`prepare.py`. It enforces the same length/discard checks and never crops samples.
For bulk preparation with that override, export `PILOT_READOUT_LAYOUT=full-row`
before submitting the updated `slurm/prepare.sbatch`. Keep this setting consistent
for all caches, including `--skip-existing` validation. `--readout-layout header`
strictly uses the reported center index. Both the requested and resolved modes,
plus the unique sample-count/center/discard metadata, are saved in provenance.

If the old converter fails before its first progress-bar iteration, no prepared
cache has yet been written and the downloaded source file is untouched. Update
`prepare.py` and rerun; do not download the volume again.

These conventions are recorded and are not claimed to duplicate the exact
HUMUS-Net preprocessing. The converter rejects non-Cartesian trajectories,
ambiguous multiple contrasts/repetitions/averages/slabs, and unsupported readouts
instead of silently selecting/mixing acquisitions. Encoding maxima are inclusive;
the native encoded grid is retained. There is no image-space crop before the
refiner. Native acquisition support, including corner cuts, is retained.

The one-volume smoke test:

1. Checks FFT inversion and normalized sensitivity reduce/expand identities.
2. Runs forward/backward/optimizer steps for every refiner.
3. Requires finite gradients and a lower same-section MSE after 30 updates.
4. Writes `input_check.png`, three overfit previews, and `smoke_report.json`.
5. Reports median warmed-up step time and peak allocated GPU memory.

The smoke test does not import SSIM/SciPy just to render previews; those modules
are loaded only when evaluation metrics are actually computed.

The timing excludes disk IO, validation, and queue time; leave margin. Inspect
`input_check.png`: the reference must look like plausible knee anatomy, and the
zero-filled image must show degradation. Passing algebra checks cannot establish
that acquisition orientation/phase conventions are anatomically correct.

To inspect locally, run on your **Mac**:

```bash
rsync -av YOUR_USC_USERNAME@hpc-transfer1.usc.edu:/scratch1/YOUR_USC_USERNAME/stanford_knee_pilot/runs/smoke-first/ \
  ./stanford-knee-smoke/
```

Alternatively, submit `sbatch --account="$CARC_ACCOUNT" slurm/smoke.sbatch` from
the experiment root after preparing the cache. Its output goes to
`runs/smoke-JOBID/` and `logs/smoke-JOBID.out`.

One volume is only a setup/overfit check. `make_split.py` intentionally refuses
to create a scientific train/validation/test split with fewer than six subjects.

## 5. Expand the dataset and freeze the split

Once the first volume passes inspection, download more using the same transfer
workflow:

```bash
.venv/bin/python download.py --uuid-file stanford_3d_fse_uuids.txt --output-dir data/raw
```

The list has 20 published IDs; usable counts and server availability must be
checked. A failed volume stops the command. If excluding a corrupt/unavailable
volume, record the ID and reason in your experiment notes. Use every successfully
verified subject if time permits; choose any subset before evaluating models.

Prepare all downloaded volumes on a CPU compute node:

```bash
sbatch --account="$CARC_ACCOUNT" slurm/prepare.sbatch
squeue --me
```

The job skips an existing cache only when its preprocessing settings and source
checksum match. It retains 24 evenly spaced sections in the central half of each
volume. For different section counts use a **new cache directory** and export
`PILOT_SLICES`/`PILOT_DATA` consistently. Allow roughly 100–150 GB of working
storage until actual original/converted sizes are known.

After preparation finishes successfully:

```bash
.venv/bin/python make_split.py --data-dir data/cache --output data/split.json --seed 546
```

This creates approximately 60/20/20 subject splits. The default assumption is one
UUID per subject; verify that assumption against the dataset metadata. If several
files belong to the same patient, supply `--subject-map subjects.json`, a mapping
from cache filename (including `.h5`) to patient ID. Files from one patient will
stay together. Cache protocols must agree across all splits.

Do not change the cache or split while jobs are running. The selected sections
are correlated; the independent sample count is subjects/volumes, not pixels.

## 6. Choose the common budget, then launch the three jobs

Use the slowest warmed-up smoke timing to choose a **common** step budget that
fits in five training hours with margin for IO and validation. For example,
5,000 steps at 2 seconds/step is 2.78 hours before overhead. The first real run's
logs provide a better end-to-end estimate than the cached-section smoke test.

Defaults: 5,000 updates; Adam learning rate 0.0003; gradient clipping 1.0;
validation every 500 steps; seed 0; identical sampled example at each step for
every model. Best checkpoint is selected by equal-volume validation NMSE.

```bash
export PILOT_STEPS=5000
export PILOT_HOURS=5
sbatch --account="$CARC_ACCOUNT" slurm/local.sbatch
sbatch --account="$CARC_ACCOUNT" slurm/dilated.sbatch
sbatch --account="$CARC_ACCOUNT" slurm/unet.sbatch
squeue --me
```

Each job requests one V100, four CPU cores, 32 GB host RAM, and six hours walltime.
No node is pinned; the three jobs can run on separate nodes. Each writes
`runs/MODEL_seed0/` with protocol, environment, history, `last.pt`, and `best.pt`.
A complete-budget job evaluates its best checkpoint on the held-out test split
once and writes `eval_test/`. An incomplete-budget job saves and skips test
evaluation. Training logs identify completed steps; check for time limits.

To resume an interrupted run, retain the original protocol and run directory:

```bash
PILOT_RESUME=1 sbatch --account="$CARC_ACCOUNT" slurm/local.sbatch
```

Repeat for any other incomplete model. Keep `PILOT_STEPS`, learning rate, seeds,
width and cascade count identical to the original. Walltime/worker count may
change. Mid-epoch example order is reproducible by step. History times accumulate
across resumed sessions and exclude queue time. A power loss
between checkpoints can discard the last <500 updates.

The common learning rate is a time-limited pilot choice, not proof of equally
well-tuned optimization. If a model diverges or learns slowly, use validation-only
diagnostics; do not repeatedly tune on test metrics. Set `PILOT_LR` for all jobs
in a new experiment directory to compare a different common learning rate.

## 7. Collect the comparison

After all three jobs finish their common step budgets:

```bash
.venv/bin/python summarize.py \
  --runs runs/local_seed0 runs/dilated_seed0 runs/unet_seed0 \
  --output-dir runs/comparison
```

Summarization checks protocol compatibility, writes learning curves against steps
and elapsed time, and creates a per-volume paired-difference CSV. A negative
`MODEL_minus_local_nmse` and positive `MODEL_minus_local_ssim` favor that model.
Compare against the zero-filled baseline as well. Metrics undo per-section input
scaling, use only selected sections, and are averaged equally over volumes.
SSIM uses reference-volume maximum as data range and unclipped predictions.

Claim only performance under the specified pilot data/training budget. A single
seed, small held-out set, approximate maps, altered cascades and differing FLOPs
limit conclusions. Lower training error alone does not distinguish easier
optimization from better representation. Equal steps do not mean equal compute.
The supplied experiments do not establish the cause of VarNet's historical rank.

## Files and source references

- `download.py`: validated/resumable public-volume download.
- `prepare.py`: geometry-aware cache creation, fixed maps/masks/scaling/provenance.
- `models.py`, `physics.py`: three refiners and shared complex encoding/cascades.
- `smoke.py`: one-section overfit and timing on all models.
- `make_split.py`, `train.py`: frozen subject splits, training and resumption.
- `evaluate.py`, `summarize.py`: held-out metrics, previews and paired comparisons.
- `slurm/`: CPU preparation, GPU smoke test and three independent GPU jobs.

Sources (accessed December 14, 2026):

- [HUMUS-Net dataset instructions](https://github.com/z-fabian/HUMUS-Net#datasets).
- [MRAugment Stanford download/conversion instructions](https://github.com/z-fabian/MRAugment/blob/master/data/stanford/README.md).
- [Published UUID list](https://github.com/z-fabian/MRAugment/blob/master/data/stanford/Stanford_3D_FSE_knee_uuid.txt).
- [mridata CLI and documented download endpoint](https://github.com/mikgroup/mridata-python).
- [ISMRMRD Python HDF5 layout](https://github.com/ismrmrd/ismrmrd-python/blob/master/ismrmrd/hdf5.py).
- [fastMRI VarNet architecture reference](https://github.com/facebookresearch/fastMRI/blob/main/fastmri/models/varnet.py).
- [CARC running jobs](https://www.carc.usc.edu/user-guides/hpc-systems/using-our-hpc-systems/running-jobs).
- [PyTorch previous-version installation commands](https://pytorch.org/get-started/previous-versions/).

No source implementation is vendored. The fixed-map pilot and loader are new
implementations; the UUIDs identify the dataset described by the cited sources.
