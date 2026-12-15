# Local validation

Validated December 14, 2026. These are software checks, not Stanford knee results.

Environment: macOS, Python 3.12.2, PyTorch 2.9.0 CPU, h5py 3.11.0,
scikit-image 0.24.0. The suggested CARC PyTorch 2.5.1/CUDA 12.1 environment has
not been exercised here; verify its actual GPU kernel and run the smoke test.

## Unit and numerical checks

`python -m unittest discover -s tests -v`: **17 tests passed**.

- Centered FFT inversion and fixed-map reduce/expand/projection identities.
- Exact sample count and inclusion of the contiguous ACS region.
- Ordinary/dilated CNN parameter and initialization equality; default U-Net
  parameter matching within 2%.
- Finite gradients and correct output dimensions for all refiners on odd grids.
- Layout-correct ISMRMRD HDF5 fixtures for native 3D and already sectional data.
  Native 3D uses spatial readout sections; sectional data are transposed so the
  sampling mask removes phase-encoding lines.
- Full-width legacy readouts with an unset zero center index match direct row
  placement. True oversampling and nonzero discards cannot use the full-row
  override; valid shorter readouts retain header-based placement.
- Prepared sensitivity maps depend only on acquired ACS samples; missing
  measurements remain zero in the network input.
- Train/validation/test volume and subject overlap is rejected.
- HTTP HTML responses are rejected, valid ranged downloads resume, and servers
  ignoring Range trigger a clean restart instead of corrupt append.
- Connect timeouts report whether a partial file actually exists; the default
  download URL matches the original publisher CLI's HTTP endpoint.
- In a fresh process with inherited 32-thread BLAS settings, the runtime bootstrap
  limits threads before numerical imports and caps an explicit thread request to
  the Slurm CPU allocation.

Downloader tests mock HTTP responses containing real HDF5 bytes. They do not
establish current mridata server availability.

## End-to-end command checks

`python tests/integration_check.py`: **passed** on generated fixtures.

This executes the actual command-line preparation and split tools, trains each
model for 12 CPU updates with a reduced test width, deliberately interrupts and
resumes one run, checks cumulative timing, evaluates the frozen checkpoints,
and creates the combined CSV and learning curves. It also runs the **default
width, two-cascade, three-model smoke test** for 30 updates on one 32x32 fixture.
All three default models produced finite gradients and decreased same-section
MSE. The input/mask preview was visually inspected.

All Slurm/Bash files passed `bash -n`. Python sources passed compilation.
Slurm submission itself has not been tested against a CARC scheduler.

## Outstanding external checks

No real Stanford volume was downloaded or reconstructed, no CARC login was used,
and no V100 timing or GPU-memory measurement has been obtained. On CARC, complete
the first-volume download, header conversion, anatomical image inspection and
GPU smoke test from README.md before launching the three training jobs.

Local fixture timings are not estimates of native-resolution MRI training time.

## Thread-limit regression check

The default-width, two-cascade smoke command was rerun on the cached fixture in
a fresh process with inherited `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`,
`OMP_NUM_THREADS` and `NUMEXPR_NUM_THREADS` all set to 32. The startup bootstrap
selected one thread; all three models passed their 30-update checks. Held-out
fixture evaluation also completed with those inherited settings. These are CPU
software checks; the CARC V100 run remains a user-side validation step.
