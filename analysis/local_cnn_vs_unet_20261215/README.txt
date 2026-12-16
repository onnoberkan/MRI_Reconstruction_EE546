STANFORD KNEE: LOCAL CNN AND U-NET CAPACITY FIGURES
December 15, 2026

Open outputs/Stanford_Local_CNN_vs_UNet_Figures_2026-12-15.html for the
self-contained figure gallery, numerical results, methods and missing-data note.

outputs/figures/ contains 14 figures in PNG and SVG:
- Seven CNN figures: test capacity curves, validation histories, selected-
  checkpoint train/validation/test fit, paired size differences, observed compute
  costs, and V1/V2 reconstruction previews at 1M versus 10M.
- Seven comparisons: overlaid capacity curves, validation trajectories, paired
  per-volume architecture differences, recorded compute costs, gains relative
  to each family's 1M model, and V1/V2 previews at matched nominal sizes.

outputs/tables/ contains model summaries, full per-volume evaluations and paired
comparisons. outputs/analysis_summary.json records the audit and findings.

IMPORTANT: The 20M CNN export has history through update 11,550 but no final
training summary or train/validation/test evaluations. It is shown only as
partial history / observed cost. There is no estimated 20M CNN test point.

Both archived sweeps target 20,000 updates. This is a comparison of the ten-layer
local CNN with the normalized E2E-VarNet-style U-Net. It does not include the
older pilot U-Net or the newer RBF study. Only initialization seed 0 is available.
Actual matched-size parameter counts differ by at most 3.06%.

REPRODUCTION
With Python, numpy, pandas, matplotlib and Pillow installed:
    python build_figures.py

Bundled inputs are sufficient. No checkpoint loading, GPU, training, CARC access
or original 799MB ZIP is needed. Checkpoint files were not extracted. The sources
under inputs/*/sources are frozen provenance copies and are not executed by this
analysis. inputs/reference_unet_report.html is the unchanged supplied reference.
inputs/provenance.json contains hashes of the original archive, log and report.

Optional first import from original exports:
    python build_figures.py --cnn-archive /path/to/capacity_local_four_budgets_seed0.zip \
      --unet-inputs /path/to/capacity_20261215/inputs \
      --cnn-sources /path/to/stanford_knee_pilot \
      --reference-report /path/to/Stanford_Knee_Capacity_Findings_2026-12-15.html \
      --log /path/to/capacity-16208309_2.out

The original U-Net report and all experiment sources/results remain unchanged.
MANIFEST.sha256 covers every bundled file other than itself.
