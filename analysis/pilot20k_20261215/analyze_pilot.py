"""Read-only scientific analysis of the supplied pilot archive.

Inputs are never modified. Outputs are a machine-readable summary and standalone
scientific plots. No MRI arrays, model weights, or training are needed.
"""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE / "inputs/runs/pilot20k"
OUT = HERE / "outputs"
KINDS = ["local", "dilated", "unet"]
LABELS = {"local": "Local CNN", "dilated": "Dilated CNN", "unet": "U-Net"}
COLORS = {"local": "#26456e", "dilated": "#bf6429", "unet": "#008678"}


def load_json(path):
    return json.loads(path.read_text())


def require_close(actual, expected, label, atol=1e-12):
    if not np.isclose(actual, expected, rtol=1e-10, atol=atol):
        raise ValueError(f"{label}: {actual} != {expected}")


def panel(path, column):
    """Read a panel from the supplied, fixed-layout 1680x420 preview PNG.

    These are rendered images, not original MRI intensities. Used for qualitative
    contact sheets only; quantitative metrics always come from the source CSVs.
    """
    image = plt.imread(path)
    if image.shape[:2] != (420, 1680):
        raise ValueError(f"Unexpected preview layout: {path}: {image.shape}")
    left = [38, 458, 878, 1298][column]
    return image[72:413, left:left + 344, :3]


def analyze():
    OUT.mkdir(exist_ok=True)
    split = load_json(HERE / "inputs/data/split_19vol_seed546.json")
    sets = {key: set(split[key]) for key in ["train", "val", "test"]}
    assert [len(sets[key]) for key in ["train", "val", "test"]] == [11, 4, 4]
    assert not (sets["train"] & sets["val"] or sets["train"] & sets["test"] or sets["val"] & sets["test"])
    protocols, histories, metrics, evaluations, environments, summaries = {}, {}, {}, {}, {}, {}
    for kind in KINDS:
        run = ROOT / f"{kind}_seed0"
        protocols[kind] = load_json(run / "protocol.json")
        environments[kind] = load_json(run / "environment.json")
        summaries[kind] = load_json(run / "training_summary.json")
        evaluations[kind] = load_json(run / "eval_test/summary.json")
        metrics[kind] = pd.read_csv(run / "eval_test/per_volume.csv", dtype={
            "volume": str, "subject": str, "sections": "int64", **{
                key: "float64" for key in ["nmse", "ssim", "mse", "zf_nmse", "zf_ssim", "zf_mse"]}}).set_index("volume").sort_index()
        histories[kind] = pd.read_csv(run / "history.csv", dtype={
            "step": "int64", **{key: "float64" for key in [
                "elapsed_seconds", "train_mse", "val_nmse", "step_seconds", "peak_gpu_gib"]}})
        table, history = metrics[kind], histories[kind]
        assert table.index.is_unique and set(table.index) == sets["test"]
        assert (table.sections == 24).all() and np.isfinite(table.select_dtypes("number")).all().all()
        assert history.step.tolist() == list(range(0, 20001, 50))
        assert (np.diff(history.elapsed_seconds) > 0).all()
        assert protocols[kind]["split"] == split
        assert summaries[kind]["completed_budget"] and summaries[kind]["completed_steps"] == 20000
        valid = history.dropna(subset=["val_nmse"])
        assert valid.step.tolist() == list(range(0, 20001, 500))
        best = valid.loc[valid.val_nmse.idxmin()]
        assert int(best.step) == evaluations[kind]["checkpoint_step"]
        require_close(float(best.val_nmse), summaries[kind]["best_val_nmse"], f"{kind} best validation")
        for key in ["nmse", "ssim", "mse", "zf_nmse", "zf_ssim"]:
            require_close(float(table[key].mean()), evaluations[kind]["mean_per_volume"][key], f"{kind} {key}")
        assert evaluations[kind]["data_fingerprint"] == protocols[kind]["data_fingerprint"]
    for kind in KINDS[1:]:
        for key in ["steps", "lr", "seed", "data_seed", "data_fingerprint", "split", "loss", "precision", "batch_size"]:
            assert protocols[kind][key] == protocols["local"][key], key
        for key in ["cascades", "unet_width"]:
            assert protocols[kind]["model_config"][key] == protocols["local"]["model_config"][key]
        for key in ["gpu", "torch", "cuda_runtime", "cpu_threads"]:
            assert environments[kind][key] == environments["local"][key]
        np.testing.assert_allclose(metrics[kind][["zf_nmse", "zf_ssim", "zf_mse"]],
                                   metrics["local"][["zf_nmse", "zf_ssim", "zf_mse"]], rtol=0, atol=0)
    rows = {}
    for kind in KINDS:
        history = histories[kind]
        best = history.dropna(subset=["val_nmse"]).sort_values("val_nmse").iloc[0]
        table = metrics[kind]
        rows[kind] = {
            "parameters": environments[kind]["parameters"],
            "test_nmse_mean": float(table.nmse.mean()),
            "test_ssim_mean": float(table.ssim.mean()),
            "test_nmse_min": float(table.nmse.min()), "test_nmse_max": float(table.nmse.max()),
            "nmse_reduction_vs_zf_ratio_of_means_pct": float(100 * (1 - table.nmse.mean() / table.zf_nmse.mean())),
            "best_validation_step": int(best.step), "best_validation_nmse": float(best.val_nmse),
            "last_validation_nmse": float(history.iloc[-1].val_nmse),
            "last_vs_best_validation_increase_pct": float(100 * (history.iloc[-1].val_nmse / best.val_nmse - 1)),
            "time_to_best_validation_seconds": float(best.elapsed_seconds),
            "training_validation_seconds": summaries[kind]["elapsed_seconds_total"],
            "peak_allocated_gpu_gib": float(history.peak_gpu_gib.max()),
            "logged_step_seconds_median": float(history.step_seconds.median()),
            "last_1000_step_logged_train_mse_mean": float(history.loc[history.step.between(19050, 20000), "train_mse"].mean()),
            "last_1000_step_train_snapshot_count": 20,
        }
    paired = []
    for first, second in [("local", "unet"), ("local", "dilated"), ("unet", "dilated")]:
        a, b = metrics[first], metrics[second]
        dn, ds = a.nmse - b.nmse, a.ssim - b.ssim
        paired.append({
            "first": first, "second": second, "nmse_first_minus_second_mean": float(dn.mean()),
            "ssim_first_minus_second_mean": float(ds.mean()),
            "nmse_wins_first": int((dn < 0).sum()), "ssim_wins_first": int((ds > 0).sum()),
            "nmse_relative_reduction_first_vs_second_pct": float(100 * (1 - a.nmse.mean() / b.nmse.mean())),
            "per_volume": [{"volume": name, "nmse_first_minus_second": float(dn.loc[name]),
                            "ssim_first_minus_second": float(ds.loc[name])} for name in a.index],
        })
    visual_equal = {}
    volumes = list(metrics["local"].index)
    for name in volumes:
        reference = panel(ROOT / "local_seed0/eval_test" / Path(name).with_suffix(".png"), 0)
        zf = panel(ROOT / "local_seed0/eval_test" / Path(name).with_suffix(".png"), 1)
        for kind in KINDS[1:]:
            path = ROOT / f"{kind}_seed0/eval_test" / Path(name).with_suffix(".png")
            equal = np.array_equal(reference, panel(path, 0)) and np.array_equal(zf, panel(path, 1))
            visual_equal[f"{name}:{kind}"] = equal
            if not equal:
                raise ValueError(f"Rendered reference/zero-filled panels differ for {name}, {kind}")
    results = {
        "archive_sha256": hashlib.sha256(Path('/Users/apple/Downloads/pilot20k_analysis.tar.gz').read_bytes()).hexdigest(),
        "audit": {"completed_runs": 3, "updates_per_run": 20000,
                  "same_recorded_protocol_except_refiner": True, "same_dataset_fingerprint": True,
                  "same_recorded_gpu_software": True, "same_zero_filled_metrics": True,
                  "summary_means_reconciled": True, "best_checkpoint_selection_reconciled": True,
                  "rendered_reference_and_zf_panels_identical": all(visual_equal.values()),
                  "train_volumes": 11, "validation_volumes": 4, "test_volumes": 4,
                  "test_sections_per_volume": 24, "training_seeds": 1,
                  "subject_note": split["subject_assumption"],
                  "scope": "Recorded metadata consistency; original tensors/checkpoints/source revision not in archive"},
        "models": rows, "paired_comparisons": paired,
        "efficiency": {
            "local_over_unet_training_time": rows["local"]["training_validation_seconds"] / rows["unet"]["training_validation_seconds"],
            "dilated_over_unet_training_time": rows["dilated"]["training_validation_seconds"] / rows["unet"]["training_validation_seconds"],
            "local_over_unet_peak_allocated_memory": rows["local"]["peak_allocated_gpu_gib"] / rows["unet"]["peak_allocated_gpu_gib"],
            "unet_parameter_excess_vs_local_pct": 100 * (rows["unet"]["parameters"] / rows["local"]["parameters"] - 1)},
        "limitations": ["Single initialization and four test subjects under one-UUID-per-subject assumption",
                        "Fixed masks and 24 selected sections per volume",
                        "Two cascades, fixed approximate ACS maps, custom small refiners",
                        "One shared learning rate; equal updates and nearly equal parameters, unequal compute",
                        "PNG previews only: no floating point predictions for new spatial metrics",
                        "No population-level significance or clinical interpretation claimed"],
    }
    (OUT / "analysis_summary.json").write_text(json.dumps(results, indent=2) + "\n")
    make_figures(histories, metrics, rows, volumes)
    print(json.dumps(results, indent=2))


def make_figures(histories, metrics, rows, volumes):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "semibold", "savefig.facecolor": "white"})
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.4), constrained_layout=True)
    for kind in KINDS:
        valid = histories[kind].dropna(subset=["val_nmse"])
        valid = valid[valid.step > 0]
        best = valid.loc[valid.val_nmse.idxmin()]
        axes[0, 0].plot(valid.step, valid.val_nmse, color=COLORS[kind], label=LABELS[kind], lw=1.8)
        axes[0, 0].scatter([best.step], [best.val_nmse], color=COLORS[kind], marker="*", s=130, zorder=5)
        axes[0, 1].plot(valid.elapsed_seconds / 60, valid.val_nmse, color=COLORS[kind], label=LABELS[kind], lw=1.8)
        axes[0, 1].scatter([best.elapsed_seconds / 60], [best.val_nmse], color=COLORS[kind], marker="*", s=130, zorder=5)
        axes[1, 0].plot(range(4), metrics[kind].nmse, marker="o", color=COLORS[kind], label=LABELS[kind])
        minutes = rows[kind]["training_validation_seconds"] / 60
        axes[1, 1].scatter([minutes], [rows[kind]["test_nmse_mean"]], s=85, color=COLORS[kind])
        axes[1, 1].annotate(f"{LABELS[kind]}\n{minutes:.1f} min", (minutes, rows[kind]["test_nmse_mean"]),
                           xytext=(8, -30 if kind == "local" else 8), textcoords="offset points", color=COLORS[kind])
    axes[0, 0].set(title="A  Validation error versus updates", xlabel="Training updates", ylabel="Mean volume NMSE (lower is better)")
    axes[0, 0].ticklabel_format(axis="x", style="sci", scilimits=(3, 3))
    axes[0, 0].legend(frameon=False)
    axes[0, 1].set(title="B  Validation error versus observed time", xlabel="Training + validation minutes (log scale)", ylabel="Mean volume NMSE")
    axes[0, 1].set_xscale("log")
    axes[0, 1].set_xticks([0.5, 1, 2, 5, 10, 30, 60, 180])
    axes[0, 1].get_xaxis().set_major_formatter(ScalarFormatter())
    axes[1, 0].set(title="C  Paired test-volume errors at selected checkpoints", xlabel="Held-out volume UUID prefix", ylabel="NMSE")
    axes[1, 0].set_xticks(range(4), [name[:8] for name in volumes])
    axes[1, 1].set(title="D  Test quality versus cost of 20,000 updates", xlabel="Training + validation minutes (log scale)", ylabel="Mean test-volume NMSE")
    axes[1, 1].set_xscale("log")
    axes[1, 1].set_xlim(4, 500)
    axes[1, 1].set_ylim(0.0139, 0.01595)
    axes[1, 1].set_xticks([5, 10, 30, 60, 180])
    axes[1, 1].get_xaxis().set_major_formatter(ScalarFormatter())
    for ax in axes.flat:
        ax.grid(alpha=0.2)
    fig.suptitle("Stanford knee pilot: local CNN leads quality; U-Net leads efficiency", fontsize=14)
    fig.supxlabel("One training seed; four test volumes. Stars mark validation-selected checkpoints.\n"
                  "A/B start at update 500 (initial NMSE ≈0.043 omitted); timings exclude queue and test evaluation.", fontsize=9)
    fig.savefig(OUT / "pilot_overview.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.7), constrained_layout=True)
    for kind in KINDS:
        history = histories[kind]
        smooth = history.train_mse.rolling(20, min_periods=20).mean()
        axes[0].plot(history.step, smooth, color=COLORS[kind], label=LABELS[kind])
        axes[1].plot(range(4), metrics[kind].ssim, color=COLORS[kind], marker="o", label=LABELS[kind])
    axes[0].set(title="Logged training-loss snapshots", xlabel="Training updates", ylabel="Input-normalized RSS MSE")
    axes[1].set(title="Paired test-volume structural similarity", xlabel="Held-out volume UUID prefix", ylabel="SSIM (higher is better)")
    axes[1].set_xticks(range(4), [name[:8] for name in volumes])
    axes[0].legend(frameon=False)
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.supxlabel("Training curve: moving average of 20 logged snapshots (1,000 updates); not a full training-set evaluation.", fontsize=9)
    fig.savefig(OUT / "training_snapshots_and_ssim.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(4, 5, figsize=(13, 10.8), constrained_layout=True)
    columns = [("local", 0, "Reference"), ("local", 1, "Zero-filled"),
               ("local", 2, "Local CNN"), ("dilated", 2, "Dilated CNN"), ("unet", 2, "U-Net")]
    for row, name in enumerate(volumes):
        for col, (kind, column, title) in enumerate(columns):
            path = ROOT / f"{kind}_seed0/eval_test" / Path(name).with_suffix(".png")
            axes[row, col].imshow(panel(path, column))
            axes[row, col].set_xticks([]); axes[row, col].set_yticks([])
            for spine in axes[row, col].spines.values(): spine.set_visible(False)
            if row == 0: axes[row, col].set_title(title)
            if col == 0: axes[row, col].set_ylabel(name[:8], rotation=90, labelpad=8)
    fig.suptitle("Supplied representative reconstructions: one section per held-out volume", fontsize=13)
    fig.supxlabel("Panels taken from the supplied rendered PNGs. Reference/zero-filled panels match exactly across models.\n"
                  "Full floating-point predictions were not supplied; use source CSVs for quantitative metrics.", fontsize=9)
    fig.savefig(OUT / "prediction_comparison.png", dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(4, 3, figsize=(9, 11), constrained_layout=True)
    for row, name in enumerate(volumes):
        for col, kind in enumerate(KINDS):
            path = ROOT / f"{kind}_seed0/eval_test" / Path(name).with_suffix(".png")
            axes[row, col].imshow(panel(path, 3))
            axes[row, col].set_xticks([]); axes[row, col].set_yticks([])
            for spine in axes[row, col].spines.values(): spine.set_visible(False)
            if row == 0: axes[row, col].set_title(LABELS[kind])
            if col == 0: axes[row, col].set_ylabel(name[:8], labelpad=8)
    fig.suptitle("Supplied absolute-error maps: representative sections", fontsize=13)
    fig.supxlabel("Same reference-based error color scale within each volume; scales differ between volumes.\n"
                  "Rendered PNGs support qualitative comparison, not new pixel-level measurements.", fontsize=9)
    fig.savefig(OUT / "error_comparison.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    analyze()
