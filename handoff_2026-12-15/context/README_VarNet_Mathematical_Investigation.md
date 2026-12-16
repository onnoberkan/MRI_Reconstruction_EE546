# Mathematical investigation of E2E-VarNet

Prepared December 14, 2026. This README is a handoff for continuing the investigation in a separate chat. It records the discussion, a proposed research plan, source locations, and unresolved questions. Hypotheses below are not established explanations of the published results. No training runs or new numerical experiments have been performed for this investigation.

## How to continue in a new chat

Give the new chat this file and ask it to read the source material as needed. Suggested starting request:

> Read this README and the two local study reports it references. Help me work through the proposed mathematical investigation of E2E-VarNet one step at a time. Start with the exact operator formulation, explain every operator's domain and physical meaning, and derive the projection identities with a small example. Distinguish proven identities, modeling assumptions, empirical findings, and research hypotheses. Do not start expensive experiments or assume that access to MRI datasets or trained checkpoints has been established.

The user's larger goal is to understand and eventually extend Sriram et al. (2020). The immediate goal is a mathematically grounded explanation of why E2E-VarNet performed so well and remained competitive, connecting the explanation to EE 546 lectures and to the architectural improvements in HUMUS-Net (2022).

The phrase “SOTA for so long” is a premise to investigate, not an audited historical conclusion. A suitable initial scope is **sustained competitiveness among published, reproducible methods on the fastMRI multi-coil knee benchmark between the E2E-VarNet and HUMUS-Net papers**. HUMUS-Net describes a leaderboard dominated by E2E-VarNet and related models, but also acknowledges a leading method it could not reproduce. Establishing precise dates and ranks requires a separate historical audit. Mathematical arguments alone cannot establish why competitors did or did not appear.

## User background and explanation preferences

The user is studying EE 546, Mathematics of High-dimensional Data, and wants explanations tied to those lectures. They have carefully worked through MRI acquisition, k-space, gradients, sensitivity maps, and unrolling. Questions identify topics that needed explanation; they do not establish a permanent weakness or demonstrate independent mastery.

Useful explanation habits:

- Define symbols and domains before manipulating equations. Explain what the scanner measures and what the reconstruction computes.
- Keep physical coordinates separate from the image vector: use r for physical position and x for an image.
- Keep spatial frequency separate from temporal frequency. A gradient is instantaneous; k-space position depends on accumulated gradient area.
- Distinguish a receiver coil from a k-space sample. Every coil acquires a different weighted measurement at the same sampled locations.
- Distinguish inference iterations (changing k-space estimates with fixed trained weights) from training iterations (changing weights across batches).
- Distinguish the shared sensitivity-estimator weights from the new sensitivity maps generated for each scan.
- Use small numerical examples when adjoints, projections, or Jacobians become abstract.
- Separate architecture, parameter count, data, training procedure, and compute when interpreting ablations.

## Source files and references

All local paths below were available in the original workspace. A new chat should verify access before relying on them.

### Papers

- Sriram et al. (2020), *End-to-End Variational Networks for Accelerated MRI Reconstruction*:
  `/Users/apple/Zotero/storage/53ZXNXRM/Sriram et al. - 2020 - End-to-End Variational Networks for Accelerated MRI Reconstruction.pdf`
  Online: <https://arxiv.org/abs/2004.06688> and <https://arxiv.org/html/2004.06688v2>.
- Fabian, Tinaz, and Soltanolkotabi (2022), *HUMUS-Net: Hybrid Unrolled Multi-Scale Network Architecture for Accelerated MRI Reconstruction*:
  `/Users/apple/Downloads/NeurIPS-2022-humus-net-hybrid-unrolled-multi-scale-network-architecture-for-accelerated-mri-reconstruction-Paper-Conference.pdf`
  Proceedings: <https://proceedings.neurips.cc/paper_files/paper/2022/hash/a1bb3f96e255ae1e04325ae166bcef0f-Abstract-Conference.html>.
- HUMUS-Net supplementary material (read online; no local copy was saved):
  <https://papers.nips.cc/paper_files/paper/2022/file/a1bb3f96e255ae1e04325ae166bcef0f-Supplemental-Conference.pdf>.

### Previous study reports

- `/Users/apple/Desktop/USC/Classes/EE 546/MRI K-Space and Gradient Encoding — Study Guide.md`
- `/Users/apple/Desktop/USC/Classes/EE 546/E2E-VarNet — Side-Chat Study Report.md`

The first covers acquisition physics and a 2-by-2 Fourier example. The second covers priors, adjoints, training versus reconstruction, ACS, sensitivity estimation, masks, and dataset interpretation. Treat their dataset counts as publication-specific context, not current release information.

### Lecture map

Lecture files are under `/Users/apple/Desktop/USC/Classes/EE 546/Lecture Notes/`. Page numbers below are PDF page positions, counted from 1; file numbering and printed lecture numbers do not always agree.

| File | Relevant pages/topics | Use in this investigation |
| --- | --- | --- |
| `LectureNote2.pdf` | pp. 1–9: one-point conditions, contraction, PL inequality, Lyapunov arguments | Analyze reconstruction dynamics and distinguish them from parameter-training dynamics |
| `LectureNote10.pdf` | Sparsity and compressed sensing; wavelets discussed on pp. 8–10 and 68–78 | Compare explicit sparse priors with learned priors; study restricted identifiability |
| `LectureNote13.pdf` | pp. 114–117: sparse convolutional interactions, receptive field, weight sharing | Explain architectural structure and spatial context |
| `LectureNote15.pdf` | pp. 57–59: two 3-by-3 convolutions versus one 5-by-5 convolution | Separate receptive field, nonlinear depth, and parameter count |
| `LectureNote17.pdf` | pp. 45–59: overparameterization; pp. 61–67: parameter Jacobian and Gram matrix; pp. 92–109: structured Jacobians and residual alignment | Study training speed, useful residual directions, and limits of fitting arguments |
| `LectureNote18.pdf` | pp. 38–54: training versus generalization and hyperparameter sensitivity; pp. 94–104: overparameterized factorization | Avoid equating low training error or parameter count with test performance |
| `LectureNote24.pdf` | pp. 105–110: U-Net; pp. 111–128: unrolling and E2E-VarNet; pp. 130–142: attention and HUMUS-Net | Main architecture and inverse-problem foundation |
| `LectureNote24.pdf` | pp. 223–247: sample/degradation interaction, architecture, latent structure; pp. 287 onward: data and distribution shift | Analyze benchmark headroom and generalization beyond fastMRI |

The slide concepts motivate proposed analyses. They do not directly prove claims about the trained VarNet, its SSIM loss, or its generalization.

## What the discussion has established from the papers

### E2E-VarNet's original ablation

Sriram et al. compare four models: original VN, VNU (U-Net refiners), VNU-K (multi-coil k-space state), and E2E-VN (learned sensitivity maps). The random-mask knee results are:

| Acceleration | VN | VNU | VNU-K | E2E-VN |
| --- | ---: | ---: | ---: | ---: |
| 4x | 0.813 | 0.906 | 0.907 | 0.910 |
| 6x | 0.767 | 0.886 | 0.887 | 0.892 |
| 8x | 0.762 | 0.870 | 0.871 | 0.878 |

Across random and equispaced settings, VN-to-VNU improves SSIM by 0.093–0.119. VNU-to-VNU-K adds 0.001–0.003. Learning maps adds 0–0.007, and can help more than the k-space-state change. Do not describe the k-space-state change as the unambiguous “next big jump.”

The original VN baseline has about 150,000 parameters; the U-Net variants have about 29.5 million, plus approximately 0.5 million for learned map estimation in E2E-VN. U-Net variants use 12 cascades. The VN baseline follows its earlier architecture and training procedure. Therefore, the VN-to-VNU comparison does not isolate architecture from size or training. The paper reports these ablation SSIM values to three decimals without uncertainty estimates.

### HUMUS-Net's changes and what they do not establish

HUMUS-Net retains the k-space unrolling, data-consistency structure, sensitivity-based reduce/expand operators, and ACS-based U-Net map estimator. It primarily replaces the image refiner with a HUMUS-Block:

1. A 3-by-3 convolution extracts full-resolution features F_H.
2. Convolutions reduce spatial dimensions to H/2 by W/2 and increase channels, producing F_L.
3. MUST, a multiscale hybrid Swin Transformer encoder–decoder, processes F_L.
4. Token merging halves each spatial dimension and doubles channels at successive scales; token expansion and skip connections restore resolution.
5. A reconstruction module combines deep features with retained full-resolution features and predicts a residual added to the input.

Swin attention is windowed, with shifted windows enabling communication across boundaries. It is not unrestricted global attention in each layer. A standard convolution has fixed spatial mixing weights; attention computes mixing weights from the current features. A nonlinear CNN as a whole is already content-dependent.

The Transformer input uses one token per position on the reduced feature grid. A 1-by-1 patch there does not mean one original image pixel. Direct 2-by-2 patch embedding performs poorly in their experiment, but larger patches are not mathematically guaranteed to destroy information in every possible embedding.

Other relevant changes:

- Default HUMUS-Net uses eight cascades; controlled architecture ablations use twelve to match E2E-VarNet.
- fastMRI experiments use three adjacent slices and supervise the center slice. Stanford main experiments use single slices.
- Default and large models have approximately 109M and 228M parameters, versus 30M for E2E-VarNet. Embedding dimensions are 66 and 96.
- Default HUMUS sensitivity estimator uses 16 channels; controlled ablations use eight.
- Input handling and training schedules also differ. Do not attribute the entire benchmark difference to attention.

Important evidence:

| Experiment | Main finding |
| --- | --- |
| fastMRI 8x test, training split only | SSIM: E2E-VarNet 0.8900; HUMUS-Net 0.8936; HUMUS-Net-L 0.8944 |
| Stanford 3D architecture ablations | Single-scale unrolled Transformer 0.9319; multiscale 0.9357; direct 2-by-2 patches 0.9171; HUMUS 0.9449; E2E-VarNet 0.9432 |
| Approximately parameter-matched standalone image experiment, main Table 4 | 2.5M U-Net: 0.9348; 2.4M HUMUS-Block: 0.9378; trained on Stanford magnitude images |
| Adjacent-slice ablation, supplement Table 3 | E2E-VarNet single slice: 0.9432; E2E-VarNet with neighbors: 0.9457; HUMUS without neighbors in that controlled comparison: 0.9467 |

These comparisons support architectural benefits, but do not isolate every mechanism. The standalone comparison is not a parameter-matched full fastMRI reconstruction experiment. Stanford results use three random data splits and have overlapping reported standard errors; significance of paired differences cannot be inferred from marginal error bars alone. The main Table 3 and supplemental configuration table also appear inconsistent in the prose about matching embedding dimensions: use the tabulated dimensions (Un-MS 12, HUMUS ablation 36), and verify code/configurations before claiming a width-controlled comparison.

Earlier literature search also found the following relevant primary studies. They have not been reproduced here:

- Hammernik et al., original VN: <https://arxiv.org/abs/1704.00447>. Uses a structured filter/nonlinearity/adjoint-filter regularizer, with 11-by-11 filters in that work.
- Yaman et al., *Comparison of Neural Network Architectures for Physics-Driven Deep Learning MRI Reconstruction*: <https://par.nsf.gov/servlets/purl/10148001>. In its particular unrolled setup, a roughly 41K-parameter DenseNet performed comparably to a 3.54M U-Net on 100 test slices. Different training data and reconstruction design limit transfer of the conclusion.
- Ghodrati et al., *MR image reconstruction using deep learning: evaluation of network structure and loss functions*: <https://qims.amegroups.org/article/view/29735/25733>. Cardiac study reporting comparable quality for approximately 100K ResNet and 1.3M U-Net.
- Lee et al., *ShiftNets: Deep Convolutional Neural Networks for MR Image Reconstruction & the Importance of Receptive Field of View*: <https://cds.ismrm.org/protected/19MProceedings/PDFfiles/4785.html>. Preliminary small 2x study connecting access to aliased locations with parameter efficiency.

These studies argue against parameter count as a universal explanation. They do not quantify how much of Sriram et al.'s gain is architectural.

## Central working hypothesis

E2E-VarNet combines a sufficiently expressive multiscale prior with explicit measurement constraints and scan-adaptive sensitivity estimates. This reduces both the burden on the learned image network and forward-model mismatch. Once those components work well on the benchmark distribution, later architectures may face a smaller and more difficult residual problem.

Competing explanations remain possible: unequal training, greater capacity, benchmark-specific priors, insufficient independent data, compute limits, and aggregate metrics concealing localized differences. The investigation must allow outcomes that reject the working hypothesis.

## Mathematical notation and assumptions

Use C for coil count, n for image pixels, N for training examples, t for reconstruction cascade, and s for training step. Treat complex arrays as real/imaginary pairs when taking neural-network derivatives.

For fixed sensitivity maps S = (S_1,...,S_C), define

\[
\mathcal E_S x=(S_1x,...,S_Cx),\qquad
\mathcal R_S z=\sum_{i=1}^C S_i^*z_i,
\]
\[
B_S=\mathcal F\mathcal E_S,\qquad
B_S^*=\mathcal R_S\mathcal F^{-1},\qquad A_S=MB_S.
\]

Here F acts on each coil, M is a binary orthogonal projection on acquired locations, and y denotes zero-filled measured multi-coil k-space, so My = y. Assume a unitary Fourier convention and pointwise normalization sum_i |s_i(r)|^2 = 1 where the maps are defined. Numerical stabilizers and background regions can make practical identities approximate.

Use the paper's sign convention for the learned correction:

\[
k^{t+1}=T_t(k^t;y,S)
=k^t-\eta_tM(k^t-y)+B_SD_t(B_S^*k^t),\qquad k^0=y.
\]

The correction sign may be absorbed into D_t; check implementation before comparing formulas. D_t need not be the gradient of a scalar regularizer, a proximal map, or a literal Gaussian denoiser. “Unrolled gradient descent” describes the architectural motivation, not an automatic convergence theorem. Final evaluation uses an RSS magnitude image, not the latent complex image directly.

Within a scan, maps are computed from ACS and then held fixed through cascades. Across scans, maps differ. Across training steps, estimator weights change. Local perturbation analysis must say whether it holds maps fixed or differentiates through their estimation.

## Workstream 1: operator geometry and k-space state

**Question:** What structural benefit comes from preserving full multi-coil k-space, especially with imperfect maps?

Derive

\[
B_S^*B_S=I,\qquad P_S=B_SB_S^*,\qquad P_S^*=P_S,\qquad P_S^2=P_S.
\]

P_S projects full multi-coil k-space onto range(B_S), the signals consistent with a single image and those maps. Thus R E = I, while E R is generally a projection, not identity. An image-state architecture represents states inside that range; a full k-space state can retain components outside it.

Study how masking interacts with this projection: generally M P_S is not P_S M. In particular, zero-filled measurements need not lie in range(B_S), even when the complete noiseless signal does. Incorrect maps can make even complete true coil signals inconsistent with the assumed range.

**First exercise:** build a two-pixel, two-coil toy model, derive all matrices and verify the identities. Compare retaining y with replacing it by P_S y. Then perturb the maps and compare representational restrictions and observed-data fit. Do not assume that every off-range component is useful: it can also contain noise or inconsistencies.

**Deliverable:** an exact derivation plus a toy counterexample showing why the k-space update is not merely an invertible change of coordinates from every image-state update. Start from the actual published update rather than accepting its informal derivation without checking projections.

## Workstream 2: measurement correction, stability, and error dynamics

**Question:** Does explicit data consistency reduce the correction burden and stabilize relevant error directions?

For a noiseless fully sampled coil target k*, with y = M k*, the DC step alone satisfies

\[
e^+=(I-\eta M)e,\qquad e=k-k^*.
\]

Measured errors contract for 0 < eta < 2; missing-coordinate errors remain unchanged. With measurement noise epsilon supported on acquired coordinates, add eta epsilon. This identity concerns the DC substep only. Learned eta values and the full cascade need not satisfy that contraction.

For fixed S, linearize the complete cascade:

\[
J_t=I-\eta_tM+B_S J_{D_t} B_S^*,\qquad
\delta k^T\approx J_{T-1}\cdots J_0\delta k^0.
\]

Use singular values or directional amplification of Jacobian products, not just eigenvalues of one cascade. Products can amplify disturbances even if individual eigenvalues look benign. A global Lipschitz bound is a sufficient condition that may be too pessimistic; investigate realistic perturbation directions and local neighborhoods.

If measurements themselves change, the total input-to-output derivative also contains the direct eta_t M dependence in every cascade and the derivative of the map estimator. A fixed-input state Jacobian is not by itself the complete noise-sensitivity calculation.

Possible Lyapunov candidates include total reconstruction error, acquired-data mismatch, and weighted measured/missing-coordinate error. Seek an empirical or provable local decrease under explicit assumptions, following Lecture Note 2. Do not assume each cascade monotonically improves SSIM or minimizes a fixed objective.

**Experiment:** compare full unrolling, matched refiners without DC, and stronger/weaker DC. Measure input perturbation amplification, acquired-data residual, final image error, and cascade-level behavior.

## Workstream 3: architecture, approximation, and spatial context

**Question:** Why did switching to U-Net provide most of the original improvement, and when does additional architecture stop helping?

For a target pixel or patch X and nested observations Z_local contained in Z_wide, squared-error prediction obeys

\[
\mathbb E\|X-\mathbb E[X\mid Z_{local}]\|^2
-\mathbb E\|X-\mathbb E[X\mid Z_{wide}]\|^2
=\mathbb E\|\mathbb E[X\mid Z_{wide}]-\mathbb E[X\mid Z_{local}]\|^2\ge0.
\]

Derive this identity by conditional-expectation orthogonality. It explains why access to informative wider context can reduce optimal prediction error; it does not establish that a finite trained U-Net reaches that optimum.

For ideal periodic single-coil uniform R-fold undersampling,

\[
z[n]=\frac1R\sum_{q=0}^{R-1}x[n+qN_y/R],
\]

assuming divisibility and the usual DFT normalization. This illustrates spatially distant folding. ACS, random masks, and coil sensitivities change the exact formula. At successive downsampled scales, a small convolution spans progressively larger original-image regions. Skip connections retain spatial detail. Parameter sharing imposes reusable local structure.

Compare a shallow filter-based refiner, a small U-Net, a large U-Net, and a refiner with broad receptive field but no U-shaped hierarchy. Add HUMUS only after the baseline contrasts are interpretable. Match parameter count at selected budgets, report compute/memory, and tune training comparably. The original whole VN includes Fourier-based DC and can mix information nonlocally, so do not label it globally local based only on its refiner.

**Deliverable:** quality versus parameter count and receptive field, alongside training error. Look for whether a small multiscale model captures most of the gain, whether scaling the shallow model closes the gap, and where wider context helps anatomically.

## Workstream 4: sensitivity estimation and model mismatch

**Question:** Does learning maps reduce a systematic error floor from the assumed forward operator?

Let physical data follow y = A x* + epsilon and reconstruction use A_hat = A + Delta A. Then

\[
\widehat A x^*-y=\Delta A x^*-\epsilon.
\]

When using zero-filled measurements, define noise and masking consistently. Expand the assumed DC gradient A_hat* (A_hat x* - y) to see how mismatch produces correction even at the true image.

Use synthetic images and known coil maps first. Vary ACS size and smooth map perturbations; compare known maps, classical estimates, and learned estimates. Study how the resulting mismatch relates to reconstruction error and how k-space versus image-state representations respond.

Sensitivity maps have phase/gauge ambiguities: changing image phase and compensating maps can leave coil signals unchanged. Evaluate map-induced forward predictions and final reconstruction, not only raw map MSE. End-to-end learned maps are task-useful estimates, not independently validated physical truth.

**Deliverable:** error versus mismatch and ACS size, including an oracle-map reference and explicit assumptions about map normalization.

## Workstream 5: training geometry versus representation

**Question:** Does the larger refiner fit the useful correction more easily, represent a better function, or generalize differently?

For a squared-error surrogate with stacked training outputs f_theta and targets b,

\[
L(\theta)=\tfrac12\|f_\theta-b\|^2,\qquad
r=f_\theta-b,\qquad
\dot r=-J_\theta J_\theta^\top r
\]

under gradient flow. J_theta is the parameter Jacobian, distinct from the state Jacobian in Workstream 2. Residual directions associated with large eigenvalues of its Gram matrix can decrease quickly locally. Useful conditioning means conditioning on relevant output directions; a huge vector-valued output may make the full minimum eigenvalue zero.

Compare training curves, initializations, approximate Gram spectra, and residual alignment for shallow VN and U-Net variants. Use matrix-vector products or small subsets rather than explicitly materializing enormous Jacobians. Track feature changes to test whether a fixed-kernel/lazy approximation remains meaningful.

Persistent training error suggests approximation or optimization limitations, but does not distinguish them by itself. Similar training error and different test error point toward generalization and implicit bias. Overparameterization theorems for simpler models are motivation, not direct guarantees for VarNet, Adam, or SSIM.

## Workstream 6: benchmark headroom, data, and longevity

**Question:** Did VarNet already capture most recoverable information on the tested distribution, or does the benchmark conceal larger remaining limitations?

For MSE and the same conditioning information Y,

\[
\mathbb E\|\hat X(Y)-X\|^2
=\mathbb E\|X-\mathbb E[X\mid Y]\|^2
+\mathbb E\|\hat X(Y)-\mathbb E[X\mid Y]\|^2.
\]

The first term is uncertainty left by the observation model and population; the second is excess estimator error. If a method has neighboring slices, a different mask, or other side information, its Y differs, so its uncertainty floor can differ too.

The fastMRI Bayes floor is unknown. Estimate it only in controlled synthetic distributions with a known posterior. On real data use learning curves versus volumes, capacity, cascades, and training compute. Analyze errors by feature size, scan type, acceleration, mask, and source distribution. Include differences in data preprocessing, RSS targets, and noise when interpreting metrics. SSIM is not MSE and has no identical automatic conditional-mean decomposition.

Use a secondary restricted-identifiability question from compressed sensing: for a plausible image set M_image, how small can ||A(x1-x2)|| / ||x1-x2|| be over distinct x1,x2 in that set? Poor separation means that even plausible alternatives are hard to distinguish. Do not assume coil-undersampling automatically creates an exact image-domain nullspace: multiple coils can make the operator injective yet ill-conditioned.

To explain historical persistence, separately audit reproducible models, training data, parameter count, runtime, evaluation metric, and leaderboard dates. Reuse of the same physics-informed template and expensive training are possible ecosystem explanations, not mathematical conclusions established here.

## Minimal controlled experimental design

Start small enough to understand every change. Dataset/checkpoint access, hardware, and experiment budget remain unspecified.

1. Complete operator proofs and toy examples without training.
2. Establish one reproducible E2E-VarNet baseline and final-image evaluation protocol.
3. Run the most informative refiner comparisons: small/large shallow variants and small/large U-Nets at selected matched budgets.
4. Perturb maps and vary ACS on the same test cases.
5. Analyze stability/Jacobians on a small representative subset.
6. Add HUMUS and adjacent-slice comparisons with input information held equal where possible.
7. Study scaling, distribution shift, and difficult features only after the baseline comparisons are sound.

Hold masks, ACS, splits, preprocessing, targets, loss, sensitivity estimator, and cascade count fixed when they are not the variable of interest. Tune optimization fairly; the same learning rate is not necessarily a fair comparison. Report both parameter budget and compute budget, since neither implies the other. Count all model components.

Split by scan volume and by patient when identifiers permit. Slices from one volume are correlated, and pixel count is not an independent sample count. Report per-volume paired model differences and uncertainty, plus multiple training seeds if feasible. If resampling, respect volume/patient clustering. Include SSIM for benchmark relevance, NMSE/MSE for mathematical analysis, and localized detail/error inspection.

A useful final artifact would connect each claim to a specific result: an operator identity, a stability bound or measured amplification, a controlled architectural contrast, a mismatch curve, or a scaling/generalization curve. A generic statement that “more parameters learn a better prior” is not a sufficient outcome.

## First session agenda and open decisions

Begin with Workstream 1. Fix dimensions and a Fourier convention, derive B_S* B_S and P_S, explain why M and P_S generally do not commute, and build the two-pixel/two-coil example. Then decide which small synthetic experiment would best distinguish the k-space-state hypothesis from a simple capacity explanation.

Before expensive experiments, clarify available MRI data/checkpoints, hardware, budget, whether the goal is a course explanation or a publishable extension, and whether implementation should follow the original paper or a particular repository version. These were not settled in the previous chat.

No claim has yet been proved about the trained network's global convergence, Bayes optimality, clinical reliability, or the exact cause of its leaderboard longevity. The plan deliberately separates those claims from the identities and controlled tests that can actually support them.
