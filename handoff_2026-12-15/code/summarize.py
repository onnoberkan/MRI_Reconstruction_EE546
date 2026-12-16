"""Combine learning curves and paired held-out differences; check comparability."""
import argparse
import csv
import json
from pathlib import Path

from runtime import CPU_THREADS

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs=3, type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("Use an empty output directory")
    groups = {}
    protocols = []
    for run in args.runs:
        protocol = json.loads((run / "protocol.json").read_text())
        protocols.append(protocol)
        kind = protocol["model_config"]["kind"]
        with (run / "eval_test/per_volume.csv").open() as handle:
            metrics = {row["volume"]: row for row in csv.DictReader(handle)}
        groups[kind] = {"run": run, "metrics": metrics,
                        "training": json.loads((run / "training_summary.json").read_text()),
                        "evaluation": json.loads((run / "eval_test/summary.json").read_text())}
    if set(groups) != {"local", "dilated", "unet"}:
        parser.error("Supply one run of each model")
    for key in ["steps", "lr", "seed", "data_seed", "data_fingerprint", "split", "loss", "precision", "batch_size"]:
        if any(p[key] != protocols[0][key] for p in protocols[1:]):
            parser.error(f"Runs differ in {key}; do not combine as the controlled pilot")
    for key in ["cascades", "unet_width"]:
        if any(p["model_config"][key] != protocols[0]["model_config"][key] for p in protocols[1:]):
            parser.error(f"Model configuration differs in {key}")
    volumes = set(groups["local"]["metrics"])
    if any(set(group["metrics"]) != volumes for group in groups.values()):
        parser.error("Evaluation volumes differ")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in sorted(volumes):
        row = {"volume": name, "subject": groups["local"]["metrics"][name]["subject"]}
        for kind, group in groups.items():
            for metric in ["nmse", "ssim"]:
                row[f"{kind}_{metric}"] = float(group["metrics"][name][metric])
        for kind in ["dilated", "unet"]:
            for metric in ["nmse", "ssim"]:
                row[f"{kind}_minus_local_{metric}"] = row[f"{kind}_{metric}"] - row[f"local_{metric}"]
        rows.append(row)
    with (args.output_dir / "paired_differences.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for kind, group in groups.items():
        with (group["run"] / "history.csv").open() as handle:
            values = [row for row in csv.DictReader(handle) if row["val_nmse"]]
        axes[0].plot([int(row["step"]) for row in values], [float(row["val_nmse"]) for row in values],
                     marker=".", label=kind)
        axes[1].plot([float(row["elapsed_seconds"]) / 3600 for row in values],
                     [float(row["val_nmse"]) for row in values], marker=".", label=kind)
    for ax, label in zip(axes, ["Training steps", "Elapsed hours (includes validation; excludes queue)"]):
        ax.set(xlabel=label, ylabel="Validation mean volume NMSE")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.savefig(args.output_dir / "learning_curves.png", dpi=150)
    plt.close(fig)
    completed = [group["training"]["completed_steps"] for group in groups.values()]
    summary = {kind: {"training": group["training"], "evaluation": group["evaluation"]}
               for kind, group in groups.items()}
    summary["comparison_note"] = ("All models reached the requested common step budget."
                                   if all(g["training"]["completed_budget"] for g in groups.values()) else
                                   f"WARNING: budgets incomplete; completed steps={completed}. Resume runs "
                                   "before claiming an equal-step architectural comparison.")
    summary["uncertainty_note"] = "One seed; inspect paired subject/volume differences. No significance claim."
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
