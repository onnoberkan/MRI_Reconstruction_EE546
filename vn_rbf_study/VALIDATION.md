# Local verification — December 15, 2026

Executed with Python 3.12.2 and PyTorch 2.9.0 on CPU. The archived CARC
environment uses PyTorch 2.5.1+cu121. Native GPU execution and performance of
the new RBF implementation have not been tested here.

- All **13 unit tests passed**: finite-grid adjoints, scalar-potential gradient,
  streamed versus eager values and all gradients, finite differences, projected
  constraints, capacity counts, source freezing, exact legacy k-space U-Net
  equality, three concurrent A40 allocation commands, legal debug wall limits,
  evaluation-aware completion, and shorter-window checkpoint verification.
- The compiled activation graph matched eager values and gradients using CPU
  AOT-eager. This checks graph/autograd semantics, not CUDA code generation or
  A40 speed.
- The current **k-space integration check passed** on generated 32x32 fixtures:
  two tiny budgets, both refiners, two cascades, interrupted/resumed training,
  checkpoint reconstruction, all-split evaluation, legacy control metadata,
  paired summaries, and rejection of mixed state domains. No preflight phase
  was run. An earlier image-state integration also passed before this launcher
  revision; image-state runs are not scheduled by the current launcher.
- The actual archived VNU-k controls pass the common 15k selection-window
  check. Selected steps are 11,500 / 5,000 / 4,000 for ~1M / ~10M / ~20M.
  The 15k sampled training order matches the first 15k samples of the earlier
  20k order. See VNU_K_15K_SELECTION_AUDIT.json. Source training cost remains
  20k and is preserved separately in comparison outputs.
- A mocked submission using the actual archived reference plan generated
  exactly three A40 jobs, including two debug allocations at 59 minutes, with
  no smoke jobs, array throttling, or dependencies. No CARC submission occurred.
- All study Python files parse, and all three Slurm entry scripts pass bash -n.
  Parent sources match PARENT_SOURCE_SNAPSHOT.json; existing experiment sources,
  results, plans and remote jobs were not modified.

The checks exercise mathematical and orchestration behavior, not reconstruction
quality or convergence. The large RBF model has not been trained or benchmarked
at full image resolution. The two-hour deadline can leave an incomplete run;
the summary rejects an incomplete 15k budget. No GPU smoke/preflight phase is
scheduled, per the requested run configuration.

Reproduce local checks with a working CPU PyTorch environment:

```bash
python -m unittest discover -s tests -v
python tests/integration_check.py --state-domain kspace
```

Expected negative cases include duplicate plans, source tampering, mixed state
domains and an archived checkpoint selected after the comparison cutoff.
