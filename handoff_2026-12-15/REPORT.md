# CARC Stanford knee pilot: experiment report and research handoff

Prepared December 15, 2026 (America/Los_Angeles). This document is self-contained: a new chat can use it to discuss the motivation, implementation, completed jobs, results, limitations, and proposed follow-up experiments. Supporting evidence is included in the companion ZIP. Nothing in the proposed next-steps section has been launched as part of preparing this report.

## 1. Current status and principal findings

Three custom, approximately parameter-matched MRI reconstruction models completed **20,000 training updates each on a CARC Tesla V100-PCIE-32GB**, followed by evaluation of their validation-selected checkpoints on the same four held-out volumes. They differ in the image refiner inside an otherwise shared two-cascade, fixed-sensitivity reconstruction network:

- **Local CNN:** ordinary convolutions; smallest refiner receptive field.
- **Dilated CNN:** identical parameter count and channel dimensions, with larger dilation factors.
- **Small U-Net:** multiscale encoder–decoder with skip connections; approximately the same parameter count.

The local CNN achieved the best mean test NMSE and SSIM. The U-Net was close in quality and substantially faster and smaller in measured training memory. The dilated CNN performed worst on the aggregate scores and was slowest in the full training runs.

| Model | Parameters | Test NMSE ↓ | Test SSIM ↑ | Training + validation time | Peak allocated GPU memory |
| --- | ---: | ---: | ---: | ---: | ---: |
| Zero-filled baseline | — | 0.040021 | 0.838532 | — | — |
| Local CNN | 975,642 | **0.014394** | **0.910961** | 27 min 27 s | 1.307 GiB |
| Dilated CNN | 975,642 | 0.015503 | 0.904734 | 3 h 18 min 50 s | 1.461 GiB |
| Small U-Net | 982,150 | 0.015019 | 0.908894 | **6 min 56 s** | **0.202 GiB** |

These are means across **four test volumes, with 24 selected sections per volume**, from one training seed. The observation is a pilot result, not evidence that small local refiners generally outperform U-Nets. It also does not establish a clinical or fastMRI leaderboard result.

The immediate scientific conclusion is that **increasing refiner spatial context alone did not improve held-out accuracy in this particular experiment**. The next useful experiments should distinguish optimization, generalization, and computational efficiency before scaling the models or training longer.

## 2. Research motivation and how this experiment arose

The user is studying EE 546, Mathematics of High-dimensional Data, and wants to understand why E2E-VarNet works well, how its architecture relates to the lectures, and what later architectures such as HUMUS-Net change. The original plan contains six mathematical workstreams. This pilot implements an initial experiment for **Workstream 3: spatial context and the image refiner**.

The motivating question was: does a U-Net help because it can combine distant image locations, because it has more parameters, because its multiscale structure is easier to optimize, or because of other training differences? The original published VN-to-U-Net comparison does not isolate all of these factors. Our custom pilot holds several factors fixed and varies the refiner.

The user initially needed results within about 24 hours and did not have fastMRI download approval. We therefore used publicly downloadable Stanford knee data. The user ran all CARC commands and returned logs and results. The assistant authored the local experiment scripts, helped diagnose problems, and analyzed the supplied artifacts; the assistant did not directly log in to CARC.

### Why distant pixels might help

Undersampling k-space mixes spatial information. In a simplified single-coil example, let \(F\) be a unitary discrete Fourier transform, \(M\) a binary sampling mask, and \(x\) the fully sampled complex image. A zero-filled reconstruction is

\[
z=F^*MFx=h*_{\mathrm{circ}}x,
\]

where \(h\) is the mask's point-spread function, with normalization absorbed into its definition. This is circular convolution: each output pixel can contain contributions from distant true pixels. For an eight-pixel signal with uniform twofold undersampling, one example is

\[
z[j]=\tfrac12\big(x[j]+x[(j+4)\bmod 8]\big).
\]

Thus a distant location can carry information about an aliasing partner. Our actual experiment uses random masks with ACS, eight coils, and spatially varying sensitivity maps; the simple two-copy formula is explanatory, not its exact forward model.

If \(Z_{\rm local}\) denotes observations in a small reconstructed-image neighborhood and \(Z_{\rm wide}\) includes those same observations plus a wider region, then ideal conditional-mean predictors under squared loss satisfy

\[
\mathbb E\|X-\mathbb E[X\mid Z_{\rm local}]\|^2
-\mathbb E\|X-\mathbb E[X\mid Z_{\rm wide}]\|^2
=\mathbb E\|\mathbb E[X\mid Z_{\rm wide}]-\mathbb E[X\mid Z_{\rm local}]\|^2\ge0.
\]

The wider observation has access to more positions in the current image estimate, **not additional acquired k-space samples**. The identity concerns optimal predictors with nested information. It does not guarantee that a finite U-Net trained on a small dataset will beat a different CNN, or that these architecture classes are nested.

Relevant EE 546 connections are receptive fields and weight sharing (lectures 13/15), optimization and parameter Jacobians (17), generalization (18), and U-Net/unrolled reconstruction (24). The broader historical claim that VarNet was “SOTA for so long” remains a separate question requiring a benchmark-history audit.

## 3. Dataset, cohort, and preprocessing

### Dataset and final volume count

The source is the Stanford **Fullysampled 3D FSE Knees** collection distributed through mridata.org. The local manifest lists 20 UUIDs. We obtained **19 volumes**:

- `b7d435a1-2421-48d2-946c-d1b3372f7c60` returned HTTP 404 and is absent.
- `d089cbe0-48b3-4ae2-9475-53ca89ee90fe` was downloaded separately after the batch stopped at the missing UUID and is included.
- The first volume used for setup was `52c2fd53-d233-4444-8bfd-7c454240d314`.

Files were roughly 1.71 GB each in the download progress output, approximately 32.5 GB in total for 19 raw files. The actual experiment cohort is determined by the saved split, not the 20-entry download manifest or the run directory name `pilot20k` (which means 20,000 updates, not 20 volumes).

### Actual acquisition layout

The supplied preparation logs report encoded matrix `[320, 320, 1]`, eight coils, 256 section indices (0–255), and 81,920 acquisition rows per volume. These files are **already sectional according to their ISMRMRD headers**. Despite “3D” in the dataset name, this conversion did not treat raw kz planes as independent images and did not Fourier-transform the section index again.

For these header-sectional files, acquisition assembly produces axes `(section, coil, ky, kx)` and then transposes to `(section, coil, kx, ky)`. The last-axis column mask therefore removes phase-encoding **ky** lines while preserving the fully acquired readout **kx**. The retained images are 320 × 320; there is no spatial crop before the refiner.

The loader also has a separate native-3D branch that first inverse-Fourier-transforms a fully acquired readout axis to select spatial sections. That branch was not used for the logged cohort.

### Section selection, masking, targets, and scaling

Each volume contributes **24 evenly spaced sections from the central half** of its 256-section stack. The zero-based indices are generated by `np.linspace(64, 191, 24).round().astype(int)`; the exact list is in Appendix A.

The nominal acceleration is **4×**. On a fully supported 320-column grid, the mask keeps exactly 80 phase-encoding columns: **24 contiguous central ACS columns plus 56 randomly selected outer columns**. It is intersected with native acquisition support. The cache metadata records effective acceleration relative to that support; the returned results archive does not contain the cache sidecars needed to independently tabulate every effective ratio.

Masks are fixed per volume/section and reused throughout training. The random seed is derived from the first four bytes of SHA-256 of `"0:<volume_stem>:<section_index>"`, interpreted little-endian. No mask augmentation or spatial augmentation was used.

The supervised target is the root-sum-of-squares (RSS) magnitude of the fully sampled supplied coil images. For each section, a scale is computed as the **99th percentile of the acquired zero-filled RSS image**, with a small positive floor. Full k-space and the target are divided by that input-derived scale. The scale does not use unacquired target samples.

Sensitivity maps are fixed estimates obtained only from acquired ACS: inverse FFT the ACS-only coil k-space, then divide each coil image by the local coil RSS. Locations below a relative floor of \(10^{-6}\) of the section's maximum ACS RSS use a unit vector in the first coil as a numerical fallback. These maps are neither ESPIRiT estimates nor a learned sensitivity-estimation network.

### Split and independent units

The split seed is **546**, with whole volumes assigned to disjoint sets:

| Set | Volumes | Selected sections |
| --- | ---: | ---: |
| Training | 11 | 264 |
| Validation | 4 | 96 |
| Test | 4 | 96 |
| Total | 19 | 456 |

The implementation uses one UUID/volume as one subject ID. Volume overlap checks pass, but the assumption that each UUID is a different biological subject has not been independently audited against clinical source metadata. Do not present 96 correlated test sections as 96 independent patients. Exact UUID assignments are in Appendix A and `results/data/split_19vol_seed546.json`.

## 4. Reconstruction operators and the shared cascade

Ignoring the batch dimension, set \(C=8\), \(H=W=320\). The shared objects are:

| Symbol | Domain / dimensions | Meaning |
| --- | --- | --- |
| \(x\) | \(\mathbb C^{H\times W}\) | One sensitivity-combined complex image |
| \(S_i\) | \(\mathbb C^{H\times W}\), one per coil | Fixed ACS-derived coil sensitivity map |
| \(k,y\) | \(\mathbb C^{C\times H\times W}\) | Full-grid coil k-space estimate and acquired data, with zeros at missing locations |
| \(F,F^*\) | Image ↔ k-space, separately per coil | Centered unitary 2D FFT / inverse FFT, `norm="ortho"` |
| \(M\) | Binary \(H\times W\), broadcast across coils | Acquired locations; includes the ACS region |
| \(B_S\) | \(\mathbb C^{H\times W}\to\mathbb C^{C\times H\times W}\) | Multiply by each sensitivity map, then FFT |
| \(B_S^*\) | Reverse direction | Inverse FFT, multiply by conjugate maps, sum coils |
| \(D_t\) | Complex image → complex image | Learned image correction; implemented with two real/imaginary channels |

Specifically,

\[
(B_Sx)_i=F(S_ix),\qquad B_S^*k=\sum_{i=1}^{C}\overline{S_i}\,F^*k_i.
\]

Every model starts with \(k^{(0)}=y\), then applies **two cascades with separate learned weights**:

\[
k^{(t+1)}=k^{(t)}-\eta_t M(k^{(t)}-y)
-B_SD_t(B_S^*k^{(t)}),\qquad t=0,1.
\]

This uses the code's convention of **subtracting** the predicted correction. A refiner takes `[B, 2, 320, 320]` real tensors representing real/imaginary parts; the multi-coil state and maps are `[B, 8, 320, 320]` complex tensors. Each cascade's scalar \(\eta_t=2\operatorname{sigmoid}(a_t)\) starts at 1 and remains in (0,2).

The data-consistency term pulls acquired k-space entries toward the measured values. The learned term combines coils into an image, predicts a correction, then expands it back into coil k-space. The final prediction is RSS:

\[
\widehat r[p]=\sqrt{\sum_i |(F^*k_i^{(2)})[p]|^2}.
\]

This is soft data consistency: the final learned update can change measured entries. A bounded DC step alone does not prove convergence or contraction of the full learned cascade. Because \(k^{(0)}=y\), the first cascade's DC correction is identically zero; its scalar is counted among parameters but does not affect the output. This is common to all three models.

“Local CNN” describes the **image refiner**. The complete reconstruction also contains Fourier/mask operators and is not confined to a 21 × 21 neighborhood of the original acquisition.

## 5. Exact model architectures

| Detail | Local CNN | Dilated CNN | Small U-Net |
| --- | --- | --- | --- |
| Cascades | 2, untied | 2, untied | 2, untied |
| Refiner input/output | 2 real/imaginary channels | Same | Same |
| Hidden width | 82 | 82 | Base width 8 |
| Main structure | Ten 3 × 3 convolutions | Same ten convolutions with dilation | Four-level encoder–decoder, bottleneck, concatenated skips |
| Nominal refiner receptive-field side | 21 pixels | 353 pixels | About 200 pixels on deepest paths |
| Total trainable parameters | 975,642 | 975,642 | 982,150 |

**Local CNN:** channel sequence `2 → 82 → ... → 82 → 2`, ten convolutions total, stride 1, zero padding, and LeakyReLU with negative slope 0.1 after every convolution except the last. No pooling.

**Dilated CNN:** identical channels, kernel sizes, parameter count, and initialization structure. Dilation sequence is `[1, 2, 4, 8, 16, 32, 64, 32, 16, 1]`. The theoretical bounding receptive field is \(1+2\sum d=353\), exceeding the 320-pixel image width. This is not a guarantee of uniform effective influence: boundaries, large padded offsets, learned weights, and optimization matter.

**Small U-Net:** encoder widths 8, 16, 32, 64, with two 3 × 3 convolutions and LeakyReLU per block. Four 2 × 2 average-pooling operations lead to a 128-channel bottleneck on a 20 × 20 grid. The decoder uses nearest-neighbor upsampling, concatenation with encoder skips, and two-convolution blocks producing 64, 32, 16, and 8 channels. A final 1 × 1 convolution produces two output channels. Skip paths retain finer-resolution information. The quoted receptive field is a nominal deepest-path size; it is not global attention or an empirically measured effective receptive field.

The U-Net has **0.667% more parameters** than the CNNs. CNN width 82 was selected by matching the parameter count of a width-8 U-Net refiner. There is no dropout, spatial normalization, or attention. Convolution weights use Kaiming-normal initialization for slope 0.1; biases start at zero; each refiner's final convolution weights are multiplied by 0.01 for small, nonzero initial corrections.

These are custom small models with fixed maps. They are not the original structured VN baseline, the published full E2E-VarNet, or HUMUS-Net. Parameter matching also does not match floating-point work, activation sizes, kernel efficiency, or wall-clock budget.

## 6. Training, selection, and metric definitions

| Setting | Actual recorded value |
| --- | --- |
| Updates per model | 20,000 |
| Batch size / precision | 1; float32 / complex64; no AMP |
| Optimizer | Adam, constant learning rate 0.0003; other PyTorch defaults |
| Regularization / clipping | No weight decay or scheduler; gradient global norm clipped to 1 |
| Initialization seed | 0, one completed seed per model |
| Example-order seed | 546 |
| DataLoader workers | 2 |
| Training logging | Every 50 updates; 401 history rows including step 0 |
| Validation | At initialization and every 500 updates; 41 evaluations |
| Checkpoint selection | Lowest mean per-volume validation NMSE |
| Test evaluation | Frozen `best.pt`, after completion of the training budget |
| Per-session training limit | 5 hours; GPU Slurm template requests 6 hours |

The example sequence is sampled with replacement using `np.random.default_rng(546).integers(...)`. All three models therefore see the same selected sections in the same order. Twenty thousand updates correspond to about 75.8 passes over 264 sections by update count, but this is not an epoch-by-epoch exhaustive traversal.

The training script sets cuDNN benchmarking off, cuDNN deterministic mode on, and TF32 off. This is a recorded implementation setting, not a claim of complete bitwise reproducibility across all hardware and software revisions.

The training loss is mean squared error between predicted and target RSS **after each section's input-derived normalization**. Validation and test evaluation multiply predictions and targets back by the section scale. For each volume, NMSE is the total squared error divided by total target energy across its 24 selected sections:

\[
\operatorname{NMSE}_v=\frac{\sum_{s,p}(\widehat r_{v,s,p}-r_{v,s,p})^2}{\sum_{s,p}r_{v,s,p}^2}.
\]

Results average the four volume scores equally. SSIM is computed with scikit-image separately on each section, using `data_range = max(reference)` across the volume's selected sections, then averaged over sections and volumes. Predictions are not clipped before scoring. Test and validation use the same per-volume NMSE convention.

Raw original-scale test MSE is about \(2.4\)–\(2.6\times10^9\) because MRI intensity units are arbitrary; this is not evidence of overflow. Use NMSE/SSIM for the main comparisons. Training MSE and validation NMSE have different normalizations, so subtracting them does not give a generalization gap.

`best.pt` contains the validation-selected model. `last.pt` contains the final 20,000-update model. Their test performance must not be assumed equal. Only the selected checkpoints were scored in the supplied test results.

## 7. CARC environment and verified job history

Remote experiment root: `/scratch1/berkan/stanford_knee_pilot`. CARC username: `berkan`. Project account: **`read_1763`**.

All three training environments record Python **3.11.9**, PyTorch **2.5.1+cu121**, CUDA runtime **12.1**, Tesla **V100-PCIE-32GB**, and one numerical-library CPU thread. A supplied smoke-job `nvidia-smi` output showed driver 580.159.04 and driver CUDA capability 13.0; that capability display does not replace PyTorch's CUDA runtime version. The successful smoke saw approximately 31.73 GiB usable GPU memory.

| Job / stage | CARC job ID | Verified outcome | Evidence / qualification |
| --- | --- | --- | --- |
| Early single-volume prepare and smoke attempts | Not retained | Some failed during setup; later smoke passed | User-supplied errors and smoke JSON in the conversation |
| Full preparation | **16190820** | **Failed: host-memory OOM** | 17 new completed caches plus 1 validated existing cache; killed on final volume |
| Final-volume recovery | Not supplied | Final cache was subsequently available | Split and completed training include that volume; exact recovery command/resources not logged here |
| Volume split | **16190821** | Produced the expected 19-volume split | Supplied split log and identical split embedded in each training protocol |
| Local CNN train + test | **16190823** | 20,000/20,000 updates; selected-checkpoint test evaluation completed | Log, training summary, test summary, per-volume CSV |
| Dilated CNN train + test | **16190824** | Same completed budget and evaluation | Same evidence types |
| U-Net train + test | **16190825** | Same completed budget and evaluation | Same evidence types |

The current preparation template requests partition `main`, 4 CPUs, 32 GB host RAM, and 2 hours. The three current training templates request partition `gpu`, one V100, 4 CPUs, 32 GB host RAM, and 6 hours. These are template requests; no `sacct` accounting export was supplied. Training completion is verified from application logs/artifacts rather than a scheduler exit-code audit. Queue delays and complete allocation wall times are unavailable.

### Operational problems and resolutions

1. **Download HTTPS timeout.** The endpoint timed out before processing. Explicit `--base-url http://mridata.org/download`, matching the publisher CLI's historical endpoint, worked for this download. The downloader checks HTTP errors and HDF5 validity; HTML is not treated as MRI data. A separate HTTP 404 for the missing UUID was a missing-resource issue, not proof of a network outage.
2. **Legacy readout center metadata.** Full readouts had `number_of_samples=320`, `center_sample=0`, and no discards. The original header-based placement rejected them with “Readout does not fit encoded matrix; explicit oversampling handling required.” That message was not evidence of actual oversampling. A validated full-row compatibility path was added for this case, with checks against wrong lengths/nonzero discards. `--readout-layout {auto,header,full-row}` identifies the updated script. Stale server copies initially caused the old error to recur until the corrected files were copied.
3. **OpenBLAS thread creation failure.** Numerical imports attempted 32 threads. Setting `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `OMP_NUM_THREADS`, and `NUMEXPR_NUM_THREADS` to 1 before imports resolved the issue. `runtime.py` and `slurm/common.sh` now enforce the small default and honor the Slurm CPU limit. SSIM imports were also made lazy so smoke plotting does not unnecessarily load SciPy.
4. **CUDA unavailable in the interactive shell.** Activating a virtual environment does not allocate a GPU. Smoke testing was moved to a Slurm GPU allocation. An initial allocated smoke then found no prepared caches, so no report was created; correcting preparation resolved that separate problem.
5. **Full preparation OOM.** Job 16190820 processed 18 usable caches, including one already present. It read the last raw volume, `efa383b6-9446-438a-9901-1fe951653dbd.h5`, to 100% but was OOM-killed before successful cache completion. Its log explicitly reports `oom_kill` for step `16190820.0` on `b01-02`. Reading 100% of raw acquisitions did not mean the entire preparation job succeeded. This was host RAM exhaustion, not a CUDA-memory failure.
6. **Blocked split dependency.** A split submitted with `afterok:16190820` correctly could not run after that failure. The proposed recovery was to prepare only the final volume in a fresh CPU job with 64 GB RAM / 30 minutes, then change the pending split's dependency to the new successful job. The exact recovery job ID and actual allocation are unavailable. The successful split and subsequent training show that all 19 selected caches were eventually present. A later successful rerun does not automatically repair a dependency pointing to the original failed job; that dependency must be updated or the dependent job resubmitted.

The older local `VALIDATION.md` records CPU fixture checks: 17 unit tests, an end-to-end synthetic preparation/training/resume/evaluation check, Python compilation, and shell syntax checks. Its statements that real CARC data/GPU validation had not occurred were true when written and are **superseded by the returned runs documented here**. The original mathematical-investigation README likewise predates this pilot and says no numerical experiments had been run; this report supplies the later experimental record.

### Successful first-volume smoke result

The smoke used one section (source index 130), shape `[1, 8, 320, 320]`, for 30 updates. All three models had finite execution and decreased same-section loss. Approximate initial → final MSE: local 0.007286 → 0.004748; dilated 0.007344 → 0.003778; U-Net 0.007364 → 0.004762. Median measured update times were 0.0766 s, 0.1063 s, and 0.0122 s respectively. These establish setup viability and short same-section fitting, not held-out quality. The smoke job ID and its standalone JSON were not included in the returned archive; these values come from the user's pasted report.

## 8. Detailed experimental results

### Aggregate quality and checkpoint selection

| Model | Best validation NMSE | Selected update | Final validation NMSE | Test NMSE | Test SSIM | NMSE reduction from zero-filled baseline |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Local | **0.01584008** | 17,000 | 0.01613185 | **0.01439403** | **0.91096059** | 64.03% |
| Dilated | 0.01725985 | 5,500 | 0.01790473 | 0.01550257 | 0.90473384 | 61.26% |
| U-Net | 0.01704969 | 5,500 | 0.01749391 | 0.01501865 | 0.90889426 | 62.47% |

The baseline mean NMSE is 0.0400209351391833 and mean SSIM is 0.8385324576727724. Percentage reductions above are ratios of aggregate mean NMSEs, not averages of individual percentage reductions.

Local's mean test NMSE is **4.16% lower than U-Net's** and **7.15% lower than dilated's**. U-Net's is **3.12% lower than dilated's**. These are descriptive comparisons from the observed cohort, without population-significance claims.

### Per-volume NMSE (lower is better)

UUID prefixes here uniquely identify the full names in Appendix A.

| Test volume | Zero-filled | Local | Dilated | U-Net |
| --- | ---: | ---: | ---: | ---: |
| `530a812a` | 0.03607798 | 0.01118854 | 0.01104100 | **0.01096576** |
| `54c077b2` | 0.04016867 | **0.01586012** | 0.01742679 | 0.01652587 |
| `7a9f028c` | 0.04396075 | **0.01607377** | 0.01773150 | 0.01733549 |
| `b65b9167` | 0.03987635 | **0.01445367** | 0.01581099 | 0.01524749 |

### Per-volume SSIM (higher is better)

| Test volume | Zero-filled | Local | Dilated | U-Net |
| --- | ---: | ---: | ---: | ---: |
| `530a812a` | 0.89709002 | 0.95170740 | 0.95152472 | **0.95422729** |
| `54c077b2` | 0.83629878 | **0.90485599** | 0.89749981 | 0.90268957 |
| `7a9f028c` | 0.82714736 | **0.90718326** | 0.89946523 | 0.90282121 |
| `b65b9167` | 0.79359367 | **0.88009569** | 0.87044559 | 0.87583899 |

Local beats U-Net on both metrics in three of four test volumes. Local beats dilated on NMSE in three of four and SSIM in all four. U-Net beats dilated on both metrics in all four. The `530a812a` case is the exception to local's overall lead: U-Net wins there, and dilated slightly improves NMSE over local while slightly reducing SSIM.

### Cost, learning behavior, and the timing discrepancy

| Model | Total training + validation (seconds) | Median logged update (seconds) | Time to selected checkpoint | Peak allocated GPU GiB |
| --- | ---: | ---: | ---: | ---: |
| Local | 1,646.74 | 0.07789 | 23 min 21 s | 1.30664 |
| Dilated | 11,930.05 | 0.58754 | 54 min 45 s | 1.46145 |
| U-Net | 416.49 | 0.01616 | 2 min 0 s | 0.20197 |

Across the full 20,000-update budgets, U-Net was **3.95× faster than local**, **28.64× faster than dilated**, and used **6.47× less peak allocated GPU memory than local**. Pooling moves much of U-Net's work to smaller feature grids; approximately equal parameters do not imply equal activation cost.

Total times include the training loop, data loading, validation and checkpoint work, starting before initial validation. They exclude Slurm queue time, model/environment setup before the timer, and the later test evaluation. The update timer begins after batch retrieval and includes transfer, forward/backward, clipping and optimizer update; it excludes validation and checkpoint work. Memory is PyTorch's peak **allocated** memory during training, not GPU reservation, total device consumption, or a measured inference footprint.

Dilated's full-run update time (~0.588 s) is much slower than its short smoke timing (~0.106 s). One plausible implementation factor is that full training enables deterministic cuDNN while smoke does not set that same flag. This has **not been profiled or established as the cause**. Future compute forecasts should use the measured full-run values until a controlled benchmark explains the difference.

Validation selected U-Net and dilated at update 5,500, while local continued improving until 17,000. Final validation NMSE was 1.84%, 3.74%, and 2.61% above the selected best for local, dilated, and U-Net respectively. Training longer is therefore not the first proposed remedy for the wider-context models.

Over the last 1,000 updates, the mean of 20 logged training-loss snapshots was local 0.00198376, dilated 0.00166577, U-Net 0.00169701. Wider refiners fit those late snapshots better while having worse selected held-out results. This is compatible with a generalization/implicit-bias explanation, but it is not a fixed-checkpoint evaluation of the whole training set: weights and sampled sections change across snapshots.

### Plots and qualitative inspection

![Validation by updates and time, paired volume NMSE, and quality versus compute](figures/pilot_overview.png)

The validation-by-update view starts at update 500 for readability; the initial validation point is retained in the source history files. The time-axis comparison uses a logarithmic scale.

![Training-loss snapshots and paired-volume SSIM](figures/training_snapshots_and_ssim.png)

![Representative test images: reference, zero-filled, local, dilated, and U-Net](figures/prediction_comparison.png)

![Absolute-error comparisons for the same representative sections](figures/error_comparison.png)

Each image row shows a representative middle selected section (source index 130) for one test volume. Reference and zero-filled panels were confirmed pixel-identical across the original per-model PNGs, supporting the paired comparison. All models recover the large-scale anatomy; remaining visual differences are concentrated around fine structures and boundaries. Error display scales match across models within a volume, but differ between volume rows. These are rendered PNGs, not floating-point prediction arrays; they support qualitative inspection and cannot support new precise image-domain metrics or clinical claims.

## 9. Consistency checks and limits of the evidence

The returned archive was inspected without modifying the original results. Independent aggregation reconciled per-volume CSV values with reported test means. The audit also checked:

- All three training summaries report 20,000 completed updates and `completed_budget: true`.
- Recorded protocols match except for refiner kind, with matching split, seeds, step count, learning rate, precision and batch size.
- Hardware/software records and the data fingerprint agree across runs.
- The four test-volume names and zero-filled baseline scores match across models.
- Each selected checkpoint step matches the minimum validation NMSE recorded in its history.
- Train/validation/test volume assignments are disjoint; section counts match the selected protocol.
- Rendered reference/zero-filled panels match across methods for each volume.

The shared recorded data fingerprint is:

```text
f936b0aa3129a0da032cb45794c1ca4f76e4a9068ffacb9b64104d11ccf5538c
```

This fingerprint hashes the sorted JSON cache protocol metadata, including source checksums and selection/configuration fields. It is not a new bytewise hash of every cached tensor. The original MRI arrays and checkpoints are not in the returned archive, so this report cannot independently recompute model outputs or audit all tensor contents. Nor was a commit hash of the exact remote code revision captured. The included code is the current local implementation used to build the experiment, not a cryptographically verified as-run remote snapshot.

Important scientific limits are one initialization seed, four test volumes, fixed per-section masks, only 24 sections per volume, 11 training volumes, custom two-cascade models, approximate fixed maps, and one shared learning rate. Equal learning rates do not establish equally well-tuned optimization. Nominal receptive-field size alone does not measure useful context. Large dilation factors may interact with image boundaries and kernels. Test results were already examined, so subsequent architecture choices on the same four cases are exploratory rather than a fresh confirmatory test.

No confidence intervals, p-values, population superiority, clinical benefit, or claim of reproduced published VarNet/HUMUS performance follows from these runs.

## 10. What to do next — proposals, not completed experiments

1. **Explain the dilated timing before allocating more hours.** Benchmark all three models on the same cached native-size batch within one GPU allocation, with warm-up and synchronized timing. Compare the actual full-training backend settings against the smoke settings, especially deterministic cuDNN. Record both update and end-to-end data-loading time. This separates architecture cost from a possible kernel-selection effect.
2. **Measure training fit at fixed checkpoints.** Evaluate each chosen checkpoint on the entire training and validation sets using the same per-volume metric definition. The current evaluator accepts only `val`/`test`; train-set evaluation requires a deliberate code extension. Do not interpret changing-weight training snapshots as the train/test generalization gap.
3. **Repeat the parameter-matched pilot with training seeds 1 and 2.** Keep the 19-volume split, mask protocol, learning rate, data order, architecture and selection rule fixed. This measures sensitivity to initialization; it does not add independent test subjects. Save new run roots so existing evidence is preserved. Replicate seed-0 settings before changing several design choices at once.
4. **Then separate parameter-budget and compute-budget questions.** A small width series, and a U-Net allowed a matched wall-clock budget, can ask different questions. Report parameter-matched and compute-matched comparisons separately. Larger capacity can alter generalization on 11 training volumes; a faster model is not guaranteed to improve simply by using more parameters.
5. **Expand data/mask coverage if the pilot is stable.** More sections, mask augmentation and more independent training volumes are distinct changes. Preserve volume/subject separation. Use validation for design choices, and reserve or obtain a fresh held-out cohort for a later confirmatory comparison; fastMRI remains conditional on approval.
6. **Return to the mathematical workstreams.** Relate the results to receptive fields, conditional prediction, optimization geometry, and implicit bias. Learned sensitivity estimation, cascade count and stability studies are later separate experiments. No Jacobian-spectrum, context-occlusion, lesion-localization, HUMUS-Block, full E2E-VarNet reproduction, or additional-seed experiment has been performed here.

Observed seed-0 training times suggest that repeating this exact small setup is practical on a V100 once scheduled. They do not predict queue delays or the cost of larger networks/cohorts. Merely extending the present 20,000-update runs has lower priority than the checks above because the wider models selected earlier checkpoints.

## 11. Where the results live and how to continue safely

### CARC paths

```text
/scratch1/berkan/stanford_knee_pilot/
  data/raw/                         # 19 downloaded HDF5 volumes
  data/cache/                       # 24-section prepared HDF5 caches + sidecars
  data/split_19vol_seed546.json      # actual saved split
  runs/pilot20k/
    local_seed0/
    dilated_seed0/
    unet_seed0/
      protocol.json
      environment.json
      history.csv
      training_summary.json
      best.pt
      last.pt
      eval_test/
        summary.json
        per_volume.csv
        <four volume UUIDs>.png
  logs/
```

Each of the three model directories has the listed files; the indented U-Net listing illustrates the shared layout. Checkpoints and raw/prepared MRI tensors remain on CARC and were not included in the returned analysis archive.

For a read-only result check on CARC:

```bash
cd /scratch1/berkan/stanford_knee_pilot
cat runs/pilot20k/local_seed0/training_summary.json
cat runs/pilot20k/local_seed0/eval_test/summary.json
cat runs/pilot20k/dilated_seed0/eval_test/summary.json
cat runs/pilot20k/unet_seed0/eval_test/summary.json
```

When a new experiment is deliberately chosen, set all important environment overrides explicitly. The supplied Slurm wrapper defaults to **5,000**, not 20,000 updates, and defaults to `data/split.json`, not this cohort's named split. The actual completed pilot used overrides equivalent to:

```bash
export PILOT_ROOT=/scratch1/berkan/stanford_knee_pilot
export PILOT_DATA="$PILOT_ROOT/data/cache"
export PILOT_SPLIT="$PILOT_ROOT/data/split_19vol_seed546.json"
export PILOT_RUNS="$PILOT_ROOT/runs/pilot20k"
export PILOT_STEPS=20000
export PILOT_SEED=0
export PILOT_CASCADES=2
export PILOT_UNET_WIDTH=8
export PILOT_LR=0.0003
export PILOT_VALIDATE_EVERY=500
```

These document the completed setup; **do not resubmit into those completed run directories**. Use a new run root for new experiments. Training refuses a nonempty run directory without explicit resume. `PILOT_RESUME=1` loads `last.pt`; no resume was used in the three completed seed-0 runs (`resume: null`). Evaluation likewise refuses a nonempty output directory, so any intentional reevaluation needs a fresh output directory. A venv alone does not supply a GPU; use an allocated GPU job. CARC submissions should use account `read_1763`.

### Portable handoff package

The companion ZIP contains:

- `REPORT.md`: this self-contained narrative and all key numeric results.
- `figures/`: four composite analysis figures embedded above.
- `results/`: the returned split plus original per-model protocols, environments, learning histories, summaries, CSVs and PNG previews.
- `logs/`: all five supplied preparation/split/training logs.
- `code/`: the current local Python, Slurm and test files, dependency list, manifest, and earlier setup/validation documentation.
- `context/`: the original mathematical-investigation README and available earlier study guides.
- `analysis/`: the numerical audit summary and the analysis script used for the figures. That script retains local input/output path assumptions; adjust those paths before rerunning elsewhere.
- `MANIFEST.sha256`: file checksums for the packaged evidence and report.

There are no raw MRI volumes, caches, model weights, virtual environment, or `.git` history in the package. Uploading `REPORT.md` alone is enough for a new chat to understand the record; the ZIP supports source/code/figure inspection when that chat can unpack it.

### Suggested first message to another chat

> Read REPORT.md as the current record of our CARC Stanford knee pilot. We are investigating Workstream 3 of a mathematical study of E2E-VarNet for EE 546. Three approximately parameter-matched, fixed-map, two-cascade models completed 20k updates on 19 volumes split 11/4/4. Local had the best mean test scores; U-Net was fastest and used the least allocated GPU memory. Explain what the results do and do not tell us about spatial context, optimization and generalization, then help choose the smallest useful follow-up experiment. Distinguish verified outcomes from hypotheses and proposed work. Define operator dimensions before deriving equations. Do not assume this reproduces published VarNet/HUMUS results, that the four test cases are a large independent sample, or that proposed next steps have already run. Ask before launching new server jobs or changing the established experiment.

## Appendix A. Exact split and section indices

Zero-based source section indices (same selection rule for each volume):

```text
64, 70, 75, 81, 86, 92, 97, 103, 108, 114, 119, 125, 130, 136, 141, 147, 152, 158, 163, 169, 174, 180, 185, 191
```

### Training — 11 volumes

```text
226e710b-725b-4bec-840e-bf47be2b8a44.h5
280cf3f9-3b7e-4738-84e0-f72b21aa5266.h5
52c2fd53-d233-4444-8bfd-7c454240d314.h5
8ad53ab7-07f9-4864-98d0-dc43145ff588.h5
8eff1229-8074-41fa-8b5e-441b501f10e3.h5
9a740e7b-8fc3-46f9-9f70-1b7bedec37e4.h5
cc70c22f-1ddc-4a53-9503-e33d613de321.h5
d089cbe0-48b3-4ae2-9475-53ca89ee90fe.h5
dd969854-ec56-4ccc-b7ac-ff4cd7735095.h5
ec00945c-ad90-46b7-8c38-a69e9e801074.h5
efa383b6-9446-438a-9901-1fe951653dbd.h5
```

### Validation — 4 volumes

```text
1b197efe-9865-43be-ac24-f237c380513e.h5
2588bfa8-0c97-478c-aa5a-487cc88a590d.h5
38b9a8e8-2779-4979-8602-5e8e5f902863.h5
ee2efe48-1e9d-480e-9364-e53db01532d4.h5
```

### Test — 4 volumes

```text
530a812a-4870-4d01-9db4-772c853d693c.h5
54c077b2-7d68-4e77-b729-16afbccae9ac.h5
7a9f028c-8667-48aa-8e08-0acf3320c8d4.h5
b65b9167-a0d0-4295-9dd5-74641b3dd7e6.h5
```

## Appendix B. Evidence provenance

The user supplied `prepare-16190820.out`, `split-16190821.out`, `local-16190823.out`, `dilated-16190824.out`, `unet-16190825.out`, and `pilot20k_analysis.tar.gz`. Their original local location was `/Users/apple/Downloads/`. The archive contains the three run records and split, but no checkpoint tensors or raw data. Its SHA-256 is:

```text
9fd8b3ee6fd3ac169bd2e339ae3fa86a52f7b84383e4e8458b197ff285198579
```

Local analysis and figures were prepared under `stanford_knee_pilot/analysis/pilot20k_20261215/`. The report relies on supplied logs, the returned run files, and inspection of the current local code. Earlier setup details and the successful first-volume smoke result additionally rely on the conversation record. The recovery job ID, full Slurm accounting, remote code commit, and standalone smoke-report file were not supplied and are not invented here.

The context README includes pointers to the original E2E-VarNet and HUMUS-Net papers and EE 546 lecture notes. Those papers motivate this study; the numerical tables in this report are from the custom pilot, with its own data selection, maps, masks, metric convention and training budget. Earlier context documents retain their original dates and should not override this report's later status.
