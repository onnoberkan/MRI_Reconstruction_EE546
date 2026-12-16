# MRI K-Space and Gradient Encoding — Study Guide

**Updated:** December 10, 2026  
**Source:** Questions and answers in this side conversation about Sriram et al., *End-to-End Variational Networks for Accelerated MRI Reconstruction* (2020). This is a study summary, not an independent assessment.

## The whole process in one pass

1. The main magnet supplies an approximately steady field \(B_0\). An RF pulse creates transverse magnetization in selected tissue.
2. Gradient coils make the strength of the mainly \(z\)-directed field depend on position. This makes signals from different locations accumulate different phases.
3. Each receiver coil picks up one combined RF voltage from all excited tissue. The scanner converts it to complex in-phase and quadrature samples.
4. At each sampling time, the accumulated gradient areas specify one position in k-space. Each coil records its own complex value there.
5. A complete Cartesian k-space grid can be inverse Fourier transformed to a coil-weighted image. Multi-coil reconstruction must account for coil sensitivities; accelerated scans also need to address missing samples.

The core idealized relations are

\[
B_z(x,y,t)\approx B_0+G_x(t)x+G_y(t)y,
\qquad
k_x(t)=\frac{\gamma}{2\pi}\int_0^tG_x(\tau)\,d\tau,
\qquad
k_y(t)=\frac{\gamma}{2\pi}\int_0^tG_y(\tau)\,d\tau.
\]

Here \(x,y\) are **physical positions**; \(k_x,k_y\) are **spatial frequencies** in cycles per distance. The paper also uses \(x\) to denote the underlying complex image; that is a separate use of the same letter. For two positions separated by \((\Delta x,\Delta y)\), the gradient-induced phase difference is

\[
\Delta\phi=2\pi(k_x\Delta x+k_y\Delta y).
\]

For receiver coil \(i\), the paper's simplified forward model is

\[
\tilde k_i=M\mathcal F(S_i x)+\epsilon_i.
\]

The effective image \(x\) contains the scan-dependent tissue signal; \(S_i\) is the coil sensitivity, \(\mathcal F\) is Fourier encoding, \(M\) selects measured samples, and \(\epsilon_i\) is noise. Real scans can also include relaxation during readout, field errors, motion, and other effects.

![Positive x and y gradients across the imaging plane](work/gradient_xy.png)

**Read the visual:** Blue means a slightly weaker \(B_z\), red a slightly stronger \(B_z\), relative to the center. A positive \(G_x\) increases \(B_z\) from left to right; a positive \(G_y\) increases it from bottom to top. The field points along \(z\) in both cases.

## Worked 2×2 forward and inverse example

Let the effective image be

\[
X=\begin{bmatrix}a&b\\c&d\end{bmatrix},
\]

with row \(y=0\) on top and column \(x=0\) on the left. Assume one ideal coil with uniform sensitivity, full sampling, and no noise. At each k-space point, the coil records a phase-weighted sum of **all four** locations:

| Point \((k_x,k_y)\) | Spatial phase weights | Coil sample |
| --- | --- | --- |
| \((0,0)\) | \(\begin{bmatrix}+&+\\+&+\end{bmatrix}\) | \(K_{00}=a+b+c+d\) |
| \((1,0)\) | \(\begin{bmatrix}+&-\\+&-\end{bmatrix}\) | \(K_{01}=a-b+c-d\) |
| \((0,1)\) | \(\begin{bmatrix}+&+\\-&-\end{bmatrix}\) | \(K_{10}=a+b-c-d\) |
| \((1,1)\) | \(\begin{bmatrix}+&-\\-&+\end{bmatrix}\) | \(K_{11}=a-b-c+d\) |

The second subscript in this table is the \(k_x\) array index. A \(180^\circ\) phase difference makes a term negative. The inverse transform combines all four samples:

\[
\begin{aligned}
a&=(K_{00}+K_{01}+K_{10}+K_{11})/4,\\
b&=(K_{00}-K_{01}+K_{10}-K_{11})/4,\\
c&=(K_{00}+K_{01}-K_{10}-K_{11})/4,\\
d&=(K_{00}-K_{01}-K_{10}+K_{11})/4.
\end{aligned}
\]

One coil does not have to be uniform. If its sensitivities at the four locations are \(s_a,s_b,s_c,s_d\), replace \(a,b,c,d\) above with \(s_a a,s_b b,s_c c,s_d d\). The inverse transform then recovers the **coil-weighted** image \(SX\), not \(X\) directly. Missing samples also prevent this direct inverse from recovering the toy image without additional assumptions.

## Every question from this conversation, with a short answer

### A. Signals, magnets, and coils

| # | Your question | Short answer |
| --- | --- | --- |
| 1 | What is k-space? | The spatial-frequency representation of the MR signal. The scanner records complex samples there; an inverse Fourier transform combines them into an image. One k-space sample contains contributions from across the image. |
| 4 | How are magnetic gradients created? Is it one magnet at different power levels? | The main magnet supplies \(B_0\); separate \(x\), \(y\), and \(z\) gradient coil sets add small, controlled, position-dependent fields. |
| 5 | What is a gradient coil? | A shaped conductor assembly whose current makes \(B_z\) vary approximately linearly with position. It encodes location; it does not receive the signal. |
| 6 | What are receiver coils? | RF antennas near the anatomy. Each receives a different spatially weighted view of the same underlying signal, described by its sensitivity map \(S_i\). |
| 8 | What is the exact forward process of an MRI scan? | \(B_0\) prepares magnetization; RF excitation creates transverse signal; gradients encode spatial phase; coils receive induced voltages; electronics digitize complex samples along a k-space trajectory. The paper uses the simplified model \(\tilde k_i=M\mathcal F(S_i x)+\epsilon_i\). |
| 9 | What is the underlying image \(x\)? | An effective, complex, scan-dependent transverse MR image. Its magnitude reflects sequence-dependent tissue signal; its phase reflects signal angle. A single-coil inverse transform yields \(S_i x\). |
| 10 | What exactly do receiver coils record? | A time-varying RF voltage induced by the sum of signals from all excited tissue. Receiver electronics produce a time series of complex \(I+jQ\) samples. |
| 19 | Are all magnets creating \(G_x\) at the same power, or is one stronger? | There is not one magnet per location. Current-carrying conductors in the \(G_x\) assembly have coordinated currents; geometry and current direction make their fields add to a spatial slope. |
| 20 | How does the arrangement cause a gradient? | By superposition: contributions can cancel near the center but become unequal on either side. Actual winding patterns are shaped to make the resulting slope nearly linear. |
| 22 | Does a magnetic field only affect phase? | No. \(B_0\) sets equilibrium magnetization and precession frequency; RF fields tip magnetization; gradients mainly encode spatial phase and frequency. Relaxation and dephasing can also change signal amplitude. |
| 23 | What does phase mean in MRI? | The angle of the rotating transverse magnetization relative to a scanner reference. \(M_{xy}=A e^{j\phi}\): \(A\) is magnitude and \(\phi\) is phase. |
| 25 | What influences the RF signal received by each coil? | Tissue proton density and relaxation, RF excitation and timing, gradient and field-induced phase, coil sensitivity, noise, and motion. |
| 26 | What are the independent and dependent variables? | Scanner-controlled inputs include gradient and RF waveforms, sequence timing, and sampling times. Outcomes include magnetization, frequency and phase, coil voltage, complex k-space samples, and the reconstructed image. Tissue parameters are influential but not scanner-controlled. |
| 27 | Is each k-space value complex? | Yes: one complex value per sampled position **per coil**. Its magnitude and phase both matter. The coil's physical voltage is real; quadrature demodulation produces the complex sample. |

### B. Gradients, coordinates, and the path through k-space

| # | Your question | Short answer |
| --- | --- | --- |
| 7 | How do the \(x,y,z\) gradients change in time? | Their currents follow programmed waveforms. In a common 2D Cartesian scan, a gradient selects the slice, a brief phase-encoding pulse selects a row, and a readout gradient traverses that row. Axis roles can change. |
| 14 | How are different \(k_x,k_y\) values achieved? | By accumulating \(G_x\) and \(G_y\) over time. In a Cartesian scan, a \(G_y\) pulse selects a row and \(G_x\) moves across it while samples are taken. |
| 15 | What are \(G_x\) and \(G_y\)? | The spatial slopes \(\partial B_z/\partial x\) and \(\partial B_z/\partial y\), usually in mT/m. They do **not** mean the magnetic field points along \(x\) or \(y\). |
| 16 | What controls the field slope? | The conductor geometry determines its spatial pattern; current magnitude and polarity set the slope's strength and sign. |
| 17 | What are \(x\) and \(y\) in the field equation? | Physical positions, in units of distance, relative to a chosen origin. They are different from spatial-frequency coordinates \(k_x,k_y\). |
| 18 | Can a visual show \(G_x\) and \(G_y\)? | The diagram above shows \(G_x\) as a left-to-right field-strength slope and \(G_y\) as a bottom-to-top slope, both for the same \(B_z\) component. |
| 31 | Are \(G_x,G_y\) constant across space at a moment? | Approximately, within the scanner's intended imaging region. The **slope** is nearly constant; \(B_z\) itself varies with position. Real gradient fields are imperfect away from the center. |
| 32 | Do \(k_x,k_y\) measure how much gradient was applied? | They are proportional to **accumulated gradient area** from a reference time, not instantaneous gradient strength. Equal positive and negative areas can cancel. |
| 34 | If field effects accumulate, how is \(k_y\) held constant? | Once \(G_y=0\), \(dk_y/dt=0\). The previously created relative phase along \(y\) remains while \(G_x\) moves the readout along \(k_x\). |
| 35 | Do gradient coils supply pulses instead of staying on? | Yes, their currents are timed waveforms that may ramp, hold, reverse, and turn off. The main magnet \(B_0\) stays essentially constant; RF transmit pulses are separate. |
| 36 | How is \(k_x\) reset after the last sample? | It is not reset automatically. An opposite gradient area can rewind it, or a sequence can reverse direction and read another line. \(N_x\) is a sample count, not usually a physical \(k_x\) coordinate. |
| 37 | Is \(G_x\) the existing or applied gradient? | In the ideal k-space equation it is the **programmed/applied** \(x\)-gradient. The actual total slope also includes small field imperfections and transient errors. |
| 38 | If \(G_x\) changes from 1 to 2, does the old field leave a residual so the result exceeds 2? | Setting the same coil to 2 means its intended **current slope** is 2, not 1+2. The phase accumulated while it was 1 remains. Separate simultaneous gradients would add; hardware transients can cause small deviations. |
| 39 | Is \(G_x\) like acceleration and phase like velocity? | Phase is like angular **position**; frequency is its time derivative. \(G_x\) sets \(dk_x/dt\), so it is like **velocity through k-space**. A constant \(G_x\) samples many \(k_x\) values. The rate of change of \(G_x\) is analogous to k-space acceleration. |
| 40 | Why change \(G_x\) over time? | To prephase to the row's start, traverse a finite useful range, stop, rewind, or reverse for another readout. A constant gradient forever would move beyond the intended range while the signal decays. |
| 41 | Does the size of \(G_x\) do more than control k-space speed and direction? | For fixed sample timing, it changes sample spacing and k-space extent, affecting field of view and nominal resolution. In real scans it can also affect dephasing, motion/diffusion sensitivity, and slice selection when used during RF excitation. |
| 42 | Do \(G_x,G_y\) modulate the phase difference between nearby protons? | Yes: they set how fast a **relative phase** develops between nearby locations. Their accumulated areas determine the phase difference at measurement time. MRI senses collective voxel signals rather than individual protons. |

### C. Sampling and Fourier reconstruction

| # | Your question | Short answer |
| --- | --- | --- |
| 3 | How is one k-space point calculated? | It is a phase-weighted sum or integral of the coil-weighted signal from **all** spatial locations: \(K_i(\mathbf k)=\int S_i(\mathbf r)x(\mathbf r)e^{-j2\pi\mathbf k\cdot\mathbf r}d\mathbf r\). |
| 11 | Is k-space discrete, and is its resolution limited by coil count? | The Fourier domain is continuous; the scanner records discrete positions. Coil count gives simultaneous, differently weighted measurements at those positions, not a fixed number of k-space pixels. |
| 12 | What is the sampling grid? | The selected set of k-space positions. Cartesian scans use rows and columns; other scans may follow radial or spiral paths. |
| 13 | What determines grid size? | Field of view controls spacing: \(\Delta k\approx1/\mathrm{FOV}\). Desired spatial detail controls how far from the center to sample. Together they set roughly \(N\approx\mathrm{FOV}/\Delta x\). |
| 21 | What is the 2×2 one-coil forward process? | RF creates four effective signals; gradients impose one of four phase patterns; the coil records the four sums in the worked table above. Uniform coil sensitivity was a simplifying assumption. |
| 24 | What is the inverse Fourier operation? | It adds all k-space samples with conjugate phase patterns. The four formulas above recover \(a,b,c,d\) when the ideal 2×2 grid is complete. |
| 30 | How do \(k_x,k_y\) relate to spatial frequencies? | \(k_x\) gives oscillations per distance along \(x\), and \(k_y\) along \(y\). Low magnitude means broad patterns; high magnitude means tightly spaced patterns. |
| 33 | How is a value like \(K(N,0)\) measured? | For a physical \(k_y=0\) Cartesian row, a readout gradient moves continuously along \(k_x\); the receiver samples at \(N_x\) times. Array index 0 need not mean physical \(k=0\). |

### D. ACS and the center of k-space

| # | Your question | Short answer |
| --- | --- | --- |
| 2 | What does the center, or ACS, represent? | Central k-space contains low spatial frequencies: broad image structure. The ACS is a fully sampled central region used to calibrate multi-coil reconstruction. It is not the physical center of the body. |
| 28 | What is the ACS again? | The **auto-calibration signal**: central lines intentionally acquired without skipping, even when outer lines are undersampled. The paper's sensitivity-map module uses them. |
| 29 | Why is ACS important, and why does it contain much image information? | Smooth anatomy concentrates much signal energy near low frequencies; the fully sampled center yields low-resolution, unaliased coil views for estimating smooth sensitivity maps. Outer k-space still holds fine, sometimes crucial detail. |
| 43 | Is the phase change between locations slower in ACS, and why does it show broad structure? | Near central k-space, the **accumulated spatial phase difference** is small and its pattern varies slowly across the image. The instantaneous time rate can be unchanged during a constant-gradient readout. Central samples describe broad structure; ACS-only inverse transforms are blurry. |

## Five distinctions worth revisiting

1. **Current field versus accumulated phase:** \(G_x(t)\) is the current field slope; \(k_x(t)\) and relative phase depend on its time integral.
2. **Spatial variation versus time variation:** Low \(|k|\) means a slow phase pattern **across space**, not necessarily slow spin rotation **over time**.
3. **Coordinates:** \(x,y\) label tissue locations; \(k_x,k_y\) label spatial-frequency measurements.
4. **Coils versus samples:** More coils give more views at a k-space point; gradient timing and ADC sampling determine the measured points.
5. **Central energy versus detail:** ACS contains broad structure and calibration information; high spatial frequencies are needed for sharp features.

## Connection to Sriram et al.

The paper uses fully sampled ACS lines to estimate the coil sensitivity maps \(S_i\), then reconstructs from undersampled multi-coil k-space. This makes the map estimator part of the end-to-end reconstruction system. The next concepts to study are sensitivity-map estimation, the adjoint of the forward operator, data consistency, and the unrolled cascade update.

**Further reading:** [Sriram et al. (2020)](https://arxiv.org/abs/2004.06688) and [Stanford MRI signal and k-space notes](https://web.stanford.edu/class/rad229/Notes/Lecture-02/Rad229_2020_Lecture02C_MRI_Signal_Equation_and_kSpace.pdf).
