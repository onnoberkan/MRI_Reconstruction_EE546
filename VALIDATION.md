# Local validation

Validated December 14, 2026. These are software checks, not Stanford knee results.

Environment: macOS, Python 3.12.2, PyTorch 2.9.0 CPU, h5py 3.11.0,
scikit-image 0.24.0. The suggested CARC PyTorch 2.5.1/CUDA 12.1 environment has
not been exercised here; verify its actual GPU kernel and run the smoke test.

## Unit and numerical checks

`python -m unittest discover -s tests -v`: **11 tests passed**.

- Centered FFT inversion and fixed-map reduce/expand/projection identities.
- Exact sample count and inclusion of the contiguous ACS region.
- Ordinary/dilated CNN parameter and initialization equality; default U-Net
  parameter matching within 2%.
- Finite gradients and correct output dimensions for all refiners on odd grids.
- Layout-correct ISMRMRD HDF5 fixtures for native 3D and already sectional data.
  Native 3D uses spatial readout sections; sectional data are transposed so the
  sampling mask removes phase-encoding lines.
- Prepared sensitivity maps depend only on acquired ACS samples; missing
  measurements remain zero in the network input.
- Train/validation/test volume and subject overlap is rejected.
- HTTP HTML responses are rejected, valid ranged downloads resume, and servers
  ignoring Range trigger a clean restart instead of corrupt append.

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
