"""Report narrative restricted to the four E2E-VarNet-style U-Net sizes."""
from pathlib import Path
import csv


def build_pages(summary, root, out, width):
    models = sorted(summary["models"], key=lambda r: r["budget_m"])
    assert len(models) == 4 and {r["family"] for r in models} == {"fastmri"}
    by_size = {r["budget_m"]: r for r in models}
    contrasts = summary["contrasts"]
    gain = next(c for c in contrasts if c["comparison"] == "20M vs 1M")
    pages = []

    def p(text):
        return ("p", text)

    def h(text):
        return ("h", text)

    def table(headers, rows, widths, size=8.5):
        return ("table", headers, rows, widths, size)

    def fig(name, caption):
        return ("image", out / "figures" / f"{name}.png", caption, width)

    def add(title, subtitle, blocks):
        pages.append(dict(title=title, subtitle=subtitle, blocks=blocks))

    def size(row):
        return f"~{row['budget_m']:g}M"

    add("E2E-VarNet-style U-Net size sweep", "Stanford knee reconstruction | Findings report | December 15, 2026", [
        p("<b>Increasing width improves validation and test performance across all four tested sizes.</b> "
          "From approximately 1M to 20M total trainable parameters, mean test NMSE decreases by "
          f"<b>{gain['relative_mean_nmse_reduction_pct']:.2f}%</b> and mean test SSIM increases by "
          f"<b>{gain['ssim_difference_mean']:.6f}</b>. The ~20M model has the best mean held-out metrics in this sweep."),
        table(["Size", "Parameters", "Val NMSE", "Test NMSE", "Test SSIM", "Selected step"], [
            [size(r), f"{r['parameters']:,}", f"{r['val_nmse']:.6f}", f"{r['test_nmse']:.6f}",
             f"{r['test_ssim']:.6f}", f"{r['checkpoint_step']:,}"] for r in models
        ], [48, 94, 90, 90, 90, 100]),
        fig("capacity_curves", "Figure 1. Four sizes of the same normalized U-Net family. "
            "All runs complete 20,000 updates; evaluation uses validation-selected checkpoints. "
            "Each point is the mean over four test volumes. Parameter axes use actual counts on a logarithmic scale."),
        p("The ~20M model improves both NMSE and SSIM on <b>all four test volumes</b> relative to ~1M. "
          "The aggregate gains persist from ~10M to ~20M, so the tested range does not establish a performance plateau."),
        p("<b>Scope:</b> this report compares only the E2E-VarNet-style U-Net across sizes. The underlying model "
          "identifier in the archived code is fastmri_unet. Parameter counts include both reconstruction cascades "
          "and their data-consistency scalars, rather than one refiner in isolation."),
        p("There is one initialization seed and an 11/4/4-volume training/validation/test split, with 24 selected "
          "sections per volume. The test volumes were already inspected during development. Findings are exploratory."),
    ])

    add("Architecture, protocol and audit", "Width changes; the acquisition model and reconstruction recipe stay fixed", [
        table(["Component", "Recorded configuration"], [
            ["Refiner", "Four-level normalized U-Net; average-pooling encoder; skip connections; learned transposed-convolution upsampling."],
            ["Normalization", "Separate real/imaginary input mean/std normalization, reversed at output; instance normalization in feature blocks."],
            ["Size variable", "Base widths 8, 18, 26, 36, yielding 969,798 / 4,908,678 / 10,241,094 / 19,633,254 total parameters."],
            ["Cohort", "19 volumes; 11/4/4 train/validation/test; 24 sections each (264/96/96 sections)."],
            ["Measurements", "320 x 320 sections; fixed random 4x column masks with 24 ACS columns; same masks at every size."],
            ["Outer reconstruction", "Two untied k-space cascades; fixed ACS-derived sensitivity maps; DC coefficient 2*sigmoid(logit)."],
            ["Training", "20,000 updates; Adam 0.0003; batch one; clipping at 1; no augmentation; FP32/complex64."],
            ["Loss and scaling", "Reference RSS MSE after section scaling by acquired zero-filled RSS 99th percentile."],
            ["Randomness", "Initialization seed 0; example-order seed 546; fixed cache, maps, split and mask realization."],
            ["Selection/evaluation", "Validation mean-volume NMSE every 500 updates; full train/validation/test evaluation at the same selected best.pt."],
            ["Environment", "Python 3.11.9; PyTorch 2.5.1+cu121; CUDA 12.1; Tesla V100-PCIE-32GB; one CPU library thread."],
        ], [109, 403], 8.1),
        p("<b>Meaning of E2E-VarNet-style:</b> the name identifies the normalized image-refiner recipe adapted from "
          "fastMRI. These experiments retain two cascades, fixed sensitivity maps and RSS MSE supervision. "
          "They do not reproduce the complete published E2E-VarNet training setup or a fastMRI leaderboard result."),
        h("Evidence checked"),
        p(f"The focused analysis passed <b>{summary['checks_passed']} consistency checks</b> covering all four runs. "
          "All budgets completed, histories and validation schedules are complete, CSV means agree with summaries, "
          "and every evaluation uses its validation-selected checkpoint. The nine archived source files match the "
          "selected plan's SHA-256 manifest. The 19 cache sidecars reproduce the metadata fingerprint and record "
          "effective acceleration 4.0 for all 456 sections."),
        p("No weights, MRI tensors or floating-point predictions were supplied. The audit recomputes aggregates "
          "from CSVs, without rerunning inference. Metadata and source hashes do not independently establish tensor "
          "integrity or biological subject identity; the experiment treats volume UUIDs as subject identifiers."),
    ])

    add("Paired test-volume effects", "Each contrast pairs the same four volumes; positive plotted values favor the larger model", [
        table(["Comparison", "NMSE reduction", "SSIM increase", "NMSE wins", "SSIM wins"], [
            [c["comparison"], f"{c['relative_mean_nmse_reduction_pct']:.2f}%",
             f"{c['ssim_difference_mean']:+.6f}", f"{c['nmse_wins']}/4", f"{c['ssim_wins']}/4"]
            for c in contrasts
        ], [108, 112, 112, 90, 90]),
        fig("paired_test_differences", "Figure 2. Colored dot = one test volume; diamond = mean; line = observed range. "
            "The zero line denotes equal performance. These are descriptive ranges, not confidence intervals. "
            "V1-V4 identify the same volumes throughout the report."),
        h("Endpoint comparison: ~1M versus ~20M"),
        table(["Volume", "1M NMSE", "20M NMSE", "1M SSIM", "20M SSIM"], [
            [f"V{i+1}", *[
                f"{float(next(r for r in csv.DictReader((root / 'inputs' / by_size[b]['run'] / 'eval_test/per_volume.csv').read_text().splitlines()) if r['volume'] == name)[metric]):.6f}"
                for b, metric in [(1, "nmse"), (20, "nmse"), (1, "ssim"), (20, "ssim")]
            ]]
            for i, name in enumerate(sorted(summary["split"]["test"]))
        ], [64, 112, 112, 112, 112]),
        p("The ~20M-versus-~1M change is consistent in direction across the four volumes: NMSE decreases by "
          f"{abs(gain['nmse_difference_max']):.6f} to {abs(gain['nmse_difference_min']):.6f}, while SSIM increases by "
          f"{gain['ssim_difference_min']:.6f} to {gain['ssim_difference_max']:.6f}. "
          "Consistency in four cases is useful descriptive evidence, but does not establish population significance."),
    ])

    add("Training and checkpoint selection", "The reported checkpoint moves earlier as model width increases", [
        fig("validation_trajectories", "Figure 3. Raw validation mean-volume NMSE every 500 updates. Dots mark selected minima; "
            "the step-0 point is omitted for readability."),
        table(["Size", "Selected step", "Train NMSE", "Best val NMSE", "Final vs best val"], [
            [size(r), f"{r['checkpoint_step']:,}", f"{r['train_nmse']:.6f}", f"{r['val_nmse']:.6f}",
             f"+{r['final_vs_best_val_pct']:.2f}%"] for r in models
        ], [60, 104, 112, 112, 124]),
        fig("fixed_checkpoint_fit", "Figure 4. Full train, validation and test sets evaluated at the same selected checkpoint within each run. "
            "Selected training NMSE is not monotone with size; all reported metrics use per-volume aggregation."),
        p("Selection moves from update 11,500 at ~1M to 4,000 at ~20M. The ~20M final validation NMSE is 7.99% "
          "above its minimum. Its selected training NMSE is higher than ~10M's, while its held-out metrics are better. "
          "The checkpoints have different training ages, so this does not identify an approximation or optimization mechanism. "
          "Equal maximum updates do not imply equal checkpoint ages or equal compute."),
    ])

    add("Compute and memory", "Four separate V100 jobs; update budgets match, compute budgets do not", [
        fig("compute_costs", "Figure 5. Training/validation wall time, median logged update duration and peak PyTorch-allocated GPU memory. "
            "Wall time excludes preflight, final evaluation and queueing. These are observed jobs, not controlled repeated timing benchmarks."),
        table(["Size", "Train + val min", "Update median s", "Peak allocated GiB"], [
            [size(r), f"{r['training_validation_seconds']/60:.2f}", f"{r['median_logged_step_seconds']:.4f}",
             f"{r['peak_allocated_gpu_gib']:.3f}"] for r in models
        ], [62, 150, 150, 150]),
        p("All four models fit and completed on the recorded V100. Peak allocated GPU memory increases "
          "monotonically from 0.267 GiB at ~1M to 1.163 GiB at ~20M. This excludes some runtime, "
          "allocator-reserved, driver and other-process memory."),
        p("Runtime is nonmonotone: the ~5M run takes 32.03 minutes, the ~10M run 20.85 minutes, and the ~20M "
          "run 27.16 minutes. The records do not isolate contention, kernel selection or other causes. "
          "These timings therefore do not establish an intrinsic efficiency ranking across sizes."),
        p("A matched-compute study would compare how much validation-selected reconstruction quality each "
          "size achieves under the same wall-time budget. It would require repeated timing with controlled "
          "hardware conditions and comparable optimization tuning."),
    ])

    add("Interpretation and next steps", "What the four-size sweep establishes, and what remains uncertain", [
        h("Observed finding"),
        p("Under the common recipe, increasing width improves mean validation/test NMSE and SSIM at every tested "
          "size. The ~20M model is the strongest tested configuration, and its endpoint gain occurs on all four "
          "test volumes. This supports continuing to study capacity within this refiner family."),
        h("Connection to Workstream 3"),
        p("Width changes the number of learned features and interactions without changing the four-level "
          "convolution/pooling hierarchy or its nominal receptive-field geometry. The gains therefore do not "
          "come simply from giving the larger model a wider spatial field. Spatial normalization already uses "
          "whole-feature-map statistics at every size. However, width also changes optimization "
          "dynamics. The sweep does not uniquely separate representation, optimization and implicit bias."),
        h("Checkpoint selection matters"),
        p("Larger models attain their best recorded validation values earlier. Their selected-checkpoint training "
          "fit is not monotone, and the measured validation-minus-training gap also depends on selection time "
          "and the particular volumes. Logged single-section normalized training losses should not be subtracted "
          "from physical-scale test NMSE to define a generalization gap."),
        h("Limits"),
        p("There is one initialization seed per size, four validation volumes and four previously inspected "
          "test volumes. The 96 test sections are correlated, not 96 independent patients. Subject identity "
          "is inferred from UUIDs and is not independently validated. No conclusion is established about "
          "clinical performance, a Bayes error floor, or the best architecture outside this training protocol."),
        h("Next comparisons within this family"),
        p("1. Add initialization seeds at the same four sizes to measure training variability. "
          "2. Confirm the capacity trend on additional held-out volumes or a new volume-disjoint split. "
          "3. Evaluate checkpoints at common training steps as well as validation-selected minima, and tune "
          "optimization comparably across sizes. 4. Run a separate matched-compute comparison. "
          "5. Export floating-point predictions for localized error measurements; rendered PNGs are insufficient "
          "for recomputing quantitative spatial metrics."),
    ])

    volumes = sorted(summary["split"]["test"])
    for pair in range(2):
        blocks = [p("All four test volumes are included across these two pages. Rows compare ~1M and ~20M at the "
                    "same middle selected section (source section 130). Each supplied PNG contains reference RSS, "
                    "zero-filled RSS, prediction and absolute error. The metrics in captions use all 24 sections.")]
        for i in range(pair*2, pair*2+2):
            for budget in [1, 20]:
                row = by_size[budget]
                directory = root / "inputs" / row["run"] / "eval_test"
                with (directory / "per_volume.csv").open() as handle:
                    per = next(r for r in csv.DictReader(handle) if r["volume"] == volumes[i])
                caption = (f"V{i+1} | E2E-VarNet-style ~{budget}M | "
                           f"Volume NMSE {float(per['nmse']):.6f}; SSIM {float(per['ssim']):.6f}")
                blocks.append(("image", directory / Path(volumes[i]).with_suffix(".png"), caption, 430))
        blocks.append(p("Grayscale is capped at the reference section's 99.5th percentile; the error display "
                        "maximum is 20% of that value. Quantitative evaluation uses unclipped predictions and "
                        "the reference-volume maximum as SSIM data range. No diagnoses are inferred from these previews."))
        add(f"Size comparison previews: V{pair*2+1} and V{pair*2+2}",
            "Original evaluator images; no pixel modifications", blocks)

    add("Provenance and reproducibility", "The report and supporting tables are restricted to one architecture family", [
        p("<b>Primary evidence:</b> capacity_report_20261215.tar.gz supplied by the user. "
          "Only runs/capacity_fastmri_seed0/ is selected for the model comparison. The original archive "
          "and experiment results are preserved; no training or inference was rerun."),
        p("<b>Archive SHA-256:</b> " + summary["archive_sha256"][:32] + "<br/>" + summary["archive_sha256"][32:]),
        p("<b>Metadata fingerprint:</b> " + summary["metadata_fingerprint"][:32] + "<br/>" + summary["metadata_fingerprint"][32:]),
        table(["Evidence", "Location / role"], [
            ["Frozen plan", "runs/capacity_fastmri_seed0/plan.json: four sizes, source hashes and training settings."],
            ["Per-size results", "Each model directory contains protocol.json, environment.json, training_summary.json, history.csv and eval_train/val/test outputs."],
            ["Cohort", "data/split_19vol_seed546.json and 19 data/cache/*.json sidecars."],
            ["Analysis outputs", "outputs/analysis_summary.json, audit_checks.txt and tables/: four-model metrics and paired per-volume comparisons."],
            ["Rebuild sources", "analyze_capacity.py, plot_capacity.py, report_content.py and build_report.py."],
        ], [116, 396], 8.2),
        h("Test-volume key"),
        table(["Key", "Volume UUID"], [[f"V{i+1}", Path(name).stem] for i, name in enumerate(volumes)], [50, 462]),
        h("Metric definitions"),
        p("Volume NMSE is summed squared error divided by summed reference energy over its selected sections. "
          "Reported test NMSE is the arithmetic mean of four volume NMSEs. Volume SSIM averages section SSIM "
          "using the reference-volume maximum as data range, then averages equally over volumes. Relative NMSE "
          "reductions compare aggregate means, rather than averaging per-volume percentage reductions."),
        h("Rebuild"),
        p("Extract the archive into inputs/ beside the scripts. Run analyze_capacity.py with "
          "--archive /path/to/capacity_report_20261215.tar.gz using numpy, pandas and matplotlib; "
          "then run build_report.py using reportlab and Pillow. Paths are relative to the scripts. "
          "The compact bundle contains PDF/HTML reports, numerical tables, PNG/SVG figures and these sources."),
    ])
    return pages
