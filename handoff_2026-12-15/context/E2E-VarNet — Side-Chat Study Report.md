# E2E-VarNet — side-chat study report

**Updated:** December 14, 2026  
**Scope:** The questions and answers in this side chat about Sriram et al., *End-to-End Variational Networks for Accelerated MRI Reconstruction* (2020), plus the fastMRI dataset. This is a review aid, not an independent assessment of understanding.

## The whole picture in one minute

For coil \(i\), the acquired data are modeled as

\[
\tilde k_i=M\mathcal F(S_i x)+\epsilon_i.
\]

Here \(x\) is the underlying complex image; \(S_i\) describes how coil \(i\) weights that image; \(\mathcal F\) maps it to k-space; and \(M\) keeps only acquired samples. Classical compressed sensing reconstructs \(x\) by balancing agreement with those samples against an explicit image prior. VarNet replaces the hand-designed prior correction with a learned CNN correction. E2E-VarNet also estimates the sensitivity maps from the acquired central k-space (ACS) and maintains a multi-coil k-space estimate through 12 cascades.

Two optimizations must be kept separate:

1. **Within one reconstruction:** the 12 cascades update that scan's k-space estimate \(k^0,\ldots,k^{12}\). Their trained weights stay fixed.
2. **During training:** backpropagation through the complete reconstruction updates the CNN weights, sensitivity-map estimator weights, and data-consistency weights to improve the final image's SSIM.

The model needs undersampled k-space and ACS data at inference, not fully measured k-space. The fully sampled reference is used to train and evaluate it.

## Questions and answers

### 1. What priors are used in compressed sensing?

A **prior** is an assumption that helps choose among images consistent with incomplete k-space data. The classical multi-coil objective is

\[
\hat x=\arg\min_x \frac12\sum_i\|M\mathcal F(S_i x)-\tilde k_i\|_2^2+\lambda\Psi(x).
\]

The first term fits measurements; \(\Psi(x)\) favors plausible images; \(\lambda\) sets the tradeoff. Common examples are **wavelet sparsity**, where relatively few transform coefficients are large, and **total variation**, which favors broad smooth regions while allowing edges. Sparsity need not mean most image pixels are zero. A prior that is too strong can remove real detail. The sampling mask and coil sensitivity maps describe acquisition; they are not themselves the image prior.

### 2. How does a CNN do the same thing in VarNet?

A classical iterative step uses a data-fit correction and a correction derived from the prior. VarNet uses

\[
x^{t+1}=x^t-\eta_t A^*(Ax^t-\tilde k)+\operatorname{CNN}_{\theta_t}(x^t).
\]

The CNN learns an image-shaped correction that tends to remove undersampling artifacts and preserve image structure. It plays the *role* of a prior correction, but it need not be the gradient of any explicit scalar penalty \(\Psi\). The original VarNet update is expressed in image space. E2E-VarNet keeps its state in multi-coil k-space and uses a U-Net within its refinement module.

### 3. Does the CNN learn its adjustment while gradient descent is occurring?

There are two clocks. During a **forward reconstruction**, the cascade updates the current image or k-space estimate using fixed network weights. After all cascades produce a final image, the training loss is computed. **Backpropagation and the training optimizer** then update the weights between batches. The CNN is not given a correct adjustment for each cascade; it learns indirectly from the final image loss. At inference, the trained weights remain fixed.

### 4. Are \(A\) and \(A^*\) learned parameters?

They are **operators**, not unconstrained matrices of learned numbers:

\[
A=M\mathcal F E,\qquad A^*=R\mathcal F^{-1}M.
\]

\(M\) is the known sampling mask and \(\mathcal F\) is the specified Fourier transform. \(E\) and \(R\) use sensitivity maps. Original VarNet receives maps estimated separately; E2E-VarNet uses maps produced by its learned sensitivity-map estimator. Thus training can change \(A\) and \(A^*\) **indirectly through the estimated maps**, while their operator structure remains fixed. \(A^*\) is constructed as the adjoint of \(A\) for a given set of maps.

### 5. What does VarNet learn during training?

In the paper's VarNet update, it learns each cascade's CNN parameters \(\theta_t\) and data-consistency coefficient \(\eta_t\). E2E-VarNet additionally learns the weights \(\theta_{\mathrm{SME}}\) of the sensitivity-map estimation network. The sensitivity **maps output for one scan** are intermediate results, not one global trainable map. Neither the sampling mask nor the Fourier transform is trained. The changing reconstruction \(x^t\) or \(k^t\) is also not a persistent parameter shared across scans.

### 6. Does VarNet take only 12 gradient-descent steps?

**E2E-VarNet in this paper uses 12 cascades**, so it performs 12 learned reconstruction updates per scan. A cascade is *inspired by* a gradient step but includes data consistency and a U-Net refinement; it is not plain gradient descent. Each U-Net contains multiple neural-network layers. The training optimizer takes many separate parameter-update steps over batches and epochs. Twelve is an architecture choice, not a rule for every VarNet; the paper's original-VN baseline follows its earlier architecture.

### 7. What optimization function does E2E-VarNet train against?

Writing all learned parameters as \(\Theta=\{\theta_{\mathrm{SME}},\theta_1,\ldots,\theta_T,\eta_1,\ldots,\eta_T\}\), its supervised training objective is

\[
\Theta^*=\arg\min_{\Theta}\frac1N\sum_{n=1}^{N}
\left[-\operatorname{SSIM}\bigl(\hat x_{\Theta}(\tilde k_n),x_n^*\bigr)\right].
\]

\(\hat x_{\Theta}\) is the final RSS magnitude image and \(x_n^*\) is the reference image. Minimizing negative SSIM maximizes similarity. This is an optimization **over network parameters across training scans**, whereas the classical compressed-sensing objective above optimizes **an image for one scan**. The measured-data correction is built into each cascade; it is not a separate term in this final-image training loss.

### 8. What does \(S_i^*\) mean in the reduce operator?

The star denotes the **complex adjoint**. Since \(S_i\) multiplies each image pixel by a complex sensitivity \(s_i(\mathbf r)\), \(S_i^*\) multiplies by its complex conjugate \(\overline{s_i(\mathbf r)}\). Thus

\[
R(x_1,\ldots,x_C)(\mathbf r)=\sum_i\overline{s_i(\mathbf r)}x_i(\mathbf r).
\]

The paper normalizes maps so \(\sum_i|s_i(\mathbf r)|^2=1\). Therefore \(R(E(x))=x\) for an image \(x\). This does **not** imply \(E(R(z))=z\) for arbitrary multi-coil data \(z\). The star applies to the sensitivity operator, not to the coil image.

### 9. What do Figure 1's residual connections represent?

The straight path carries the **current multi-coil k-space estimate** to an addition point. Each cascade adds two corrections:

\[
k^{t+1}=\underbrace{k^t}_{\text{identity path}}
+\underbrace{\eta_t M(\tilde k-k^t)}_{\text{data consistency}}
+\underbrace{G_t(k^t)}_{\text{learned refinement}}.
\]

The separate line supplying the original measured \(\tilde k\) to every data-consistency module is a measurement reference; it is not the changing cascade state. The U-Net has internal skip connections, but Figure 1 does not detail them.

### 10. Does E2E-VarNet need fully sampled k-space to work?

**No at inference.** It receives an undersampled multi-coil array plus a mask identifying acquired positions. An array may have the dimensions of a full grid, but entries at missing locations are not acquired measurements. A central ACS region is fully sampled so the map estimator has calibration data. During **supervised training**, fully sampled acquisitions provide reference images; masks simulate accelerated inputs. The model's completed k-space is an estimate, not a full measurement.

### 11. How much k-space is used, and how does that compare with the tested models?

For random masks, the total acquired fraction is approximately \(1/a\), where \(a\) is the acceleration factor. The ACS fraction is **included** in that total.

| Acceleration | Total acquired lines | ACS fraction of grid width |
| --- | ---: | ---: |
| 4× | 25% | 8% |
| 6× | 16.7% | 6% |
| 8× | 12.5% | 4% |

For equispaced-mask experiments, the paper specifies 30, 22, and 16 ACS lines for its 4×, 6×, and 8× conditions. Because those central lines are added to regularly spaced outer lines, the exact sampled fraction depends on grid size and is not necessarily exactly \(1/r\). Every acquired line is observed by every coil; extra coils provide different views, not additional k-space coordinates.

**The controlled model comparisons use the same masked measurements.** On knee scans with random masks, their SSIM results were:

| Acceleration | Original VN | VNU: U-Nets | VNU-K: k-space state | E2E-VN: learned maps |
| --- | ---: | ---: | ---: | ---: |
| 4× | 0.813 | 0.906 | 0.907 | **0.910** |
| 6× | 0.767 | 0.886 | 0.887 | **0.892** |
| 8× | 0.762 | 0.870 | 0.871 | **0.878** |

The large VN-to-VNU gain is associated with the higher-capacity U-Nets. The k-space state and learned maps add smaller improvements. Fixed-map variants estimate their maps from acquired calibration data, not extra fully sampled test scans.

### 12. Are sensitivity maps scanner or participant specific? Could the model learn only this dataset?

The **estimator weights** are shared across training scans, but it outputs **new maps for each scan and coil** from that scan's ACS data. Physical sensitivity depends strongly on receiver-coil geometry and placement, and can change with participant position, body shape, and coil loading. The network is trained through final-image SSIM rather than direct supervision against known true maps, so its estimated maps are task-useful outputs, not independently validated physical measurements.

**Dataset dependence is possible.** Held-out fastMRI performance shows generalization within that benchmark, not guaranteed performance on a different scanner, coil, protocol, anatomy, or patient population. A meaningful extension would evaluate held-out scanners or coil setups and inspect preservation of subtle findings as well as aggregate image metrics.

### 13. What is the fastMRI dataset? How many scanners and participants, and did everyone have knee and brain scans?

The raw multi-coil benchmark contains fully sampled clinical k-space volumes and reference reconstructions. Undersampling masks create accelerated inputs for training and evaluation. The publication relevant to this paper reports:

| Raw k-space collection | Reported scans/volumes | Scanner systems |
| --- | ---: | --- |
| Knee | 1,594 | Four Siemens physical systems: three 3 T and one 1.5 T |
| Brain | 6,970 | Eleven Siemens magnets across five clinical locations, at 1.5 T and 3 T |

**These are scans, not a published count of distinct participants.** The collections were not designed as paired knee-and-brain acquisitions for every person, and the publications do not supply a cross-cohort person-level link. The separate **image-only DICOM** collection should not be added to these raw-data counts as if it represented more E2E-VarNet training participants. The knee DICOM publication, for example, reports 10,012 image datasets from 9,290 patients. The total number of *distinct physical scanners across both raw collections* cannot be found by simply adding 4 and 11, because scanner overlap is not specified.

## Five distinctions to recall quickly

1. **Prior versus forward model:** sparsity and total variation describe plausible images; \(M\), \(\mathcal F\), and \(S_i\) describe measurement.
2. **Reconstruction update versus training update:** \(k^t\) changes within a scan; learned weights change between training batches.
3. **Learned map estimator versus per-scan map:** shared network weights produce a fresh map from each scan's ACS.
4. **Full-sized array versus fully measured data:** a zero-filled grid can be full-sized while most of its entries were never acquired.
5. **Scan count versus participant count:** multiple volumes, sequences, or visits can belong to one person; paper scan counts do not establish unique cohort size or paired anatomy.

## Next useful checks of understanding

These are exercises to attempt before treating the ideas as independently mastered:

- Given \(M\), \(S_i\), and a toy image, write one predicted coil measurement and one data-consistency correction.
- Trace one cascade: label what is a fixed trained weight, what is computed from this scan, and what changes from \(t\) to \(t+1\).
- Explain why \(R(E(x))=x\) after map normalization, while \(E(R(z))\) generally differs from \(z\).
- Design a scanner-held-out test that could distinguish within-fastMRI performance from out-of-distribution generalization.

## Sources

- [Sriram et al., *End-to-End Variational Networks for Accelerated MRI Reconstruction* (2020)](https://arxiv.org/abs/2004.06688)
- [Zbontar et al., *fastMRI: An Open Dataset and Benchmarks for Accelerated MRI* (2019 version)](https://arxiv.org/abs/1811.08839)
- [Knoll et al., *fastMRI: A Publicly Available Raw k-Space and DICOM Dataset of Knee Images* (2020)](https://doi.org/10.1148/ryai.2020190007)
- [NYU fastMRI download page](https://fastmri.med.nyu.edu/) (its displayed subset counts may differ from the original publication; the scanner and volume counts above use the publication).
