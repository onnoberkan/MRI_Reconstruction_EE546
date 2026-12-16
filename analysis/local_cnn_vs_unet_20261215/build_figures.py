"""Reproduce audited local-CNN and U-Net figures from archived exports; no training.

First import: pass --cnn-archive, --unet-inputs, --cnn-sources, --reference-report,
and optionally --log. Subsequent builds need only the bundled inputs/ directory.
Checkpoints are deliberately neither extracted nor loaded.
"""
import argparse
import base64
import hashlib
import html
import json
import os
from pathlib import Path
import re
import shutil
import zipfile

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/ee546-mpl")
os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent
INP = ROOT / "inputs"
OUT = ROOT / "outputs"
FIG = OUT / "figures"
TABLE = OUT / "tables"
BLUE, ORANGE = "#176B91", "#C56824"
COLORS = {"unet": BLUE, "cnn": ORANGE}
NAMES = {"unet": "E2E-VarNet-style U-Net", "cnn": "Local CNN"}
VOLUME_COLORS = ["#277DA8", "#F0A33A", "#4C956C", "#A46C91"]
CHECKS, GALLERY = [], []


def read(p):
    return json.loads(p.read_text())


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def check(condition, message):
    if not condition:
        raise AssertionError(message)
    CHECKS.append(message)


def copy_file(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def import_inputs(args):
    INP.mkdir(exist_ok=True)
    provenance = read(INP / "provenance.json") if (INP / "provenance.json").exists() else {}
    if args.cnn_archive:
        provenance["cnn_archive"] = dict(name=args.cnn_archive.name, sha256=sha(args.cnn_archive))
        with zipfile.ZipFile(args.cnn_archive) as archive:
            for entry in archive.infolist():
                path = Path(entry.filename)
                if entry.is_dir() or path.is_absolute() or ".." in path.parts:
                    continue
                keep = path.suffix in {".json", ".csv"} or (path.suffix == ".png" and "eval_test" in path.parts)
                if keep:
                    dst = INP / "cnn" / path
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(entry) as src, dst.open("wb") as out:
                        shutil.copyfileobj(src, out)
    if args.unet_inputs:
        plan_path = args.unet_inputs / "runs/capacity_fastmri_seed0/plan.json"
        plan = read(plan_path)
        copy_file(plan_path, INP / "unet/plan.json")
        for job in plan["jobs"]:
            run = plan_path.parent / Path(job["run_dir"]).name
            for p in run.rglob("*"):
                if p.is_file() and (p.suffix in {".csv", ".json"} or
                                   (p.suffix == ".png" and "eval_test" in p.parts)):
                    copy_file(p, INP / "unet" / run.name / p.relative_to(run))
        for name in plan["source_sha256"]:
            copy_file(args.unet_inputs / name, INP / "unet/sources" / name)
        for p in (args.unet_inputs / "data/cache").glob("*.json"):
            copy_file(p, INP / "cohort" / p.name)
    if args.cnn_sources:
        for name, expected in read(INP / "cnn/plan.json")["source_sha256"].items():
            p = args.cnn_sources / name
            if sha(p) != expected:
                raise ValueError(f"CNN source does not match recorded hash: {p}")
            copy_file(p, INP / "cnn/sources" / name)
    if args.reference_report:
        provenance["reference_report"] = dict(name=args.reference_report.name, sha256=sha(args.reference_report))
        # Preserve the exact reference document as supplied, without changing it.
        copy_file(args.reference_report, INP / "reference_unet_report.html")
    if args.log:
        copy_file(args.log, INP / args.log.name)
        provenance["cnn_log"] = dict(name=args.log.name, sha256=sha(args.log))
    (INP / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")


def audit():
    records, volumes, histories, paths, baselines = [], [], {}, {}, {}
    plans = {f: read(INP / f / "plan.json") for f in ("unet", "cnn")}
    common = ["steps", "lr", "data_seed", "validate_every", "log_every", "loss", "selection", "precision", "batch_size", "expected_data_fingerprint"]
    check(all(plans["unet"][k] == plans["cnn"][k] for k in common), "Both plans share training, selection and data settings")
    check(plans["cnn"]["steps"] == 20000, "Comparison is the archived 20k-update experiment, not the newer 15k RBF study")
    for name in ("data.py", "physics.py", "evaluate.py", "runtime.py", "fastmri_refiner.py"):
        check(plans["cnn"]["source_sha256"][name] == plans["unet"]["source_sha256"][name],
              f"Identical shared source across experiments: {name}")
    canonical = None
    for family, plan in plans.items():
        for name, digest in plan["source_sha256"].items():
            check(sha(INP / family / "sources" / name) == digest, f"{family}: source hash {name}")
        for job in plan["jobs"]:
            label = job["label"]
            run = INP / family / Path(job["run_dir"]).name
            paths[label] = run
            protocol, env = read(run / "protocol.json"), read(run / "environment.json")
            check(protocol["model_config"] == job["model_config"], f"{label}: model configuration")
            check(env["parameters"] == job["parameters"], f"{label}: parameter count")
            for key in ("steps", "lr", "data_seed", "loss", "precision", "batch_size"):
                check(protocol[key] == plan[key], f"{label}: {key}")
            check(protocol["seed"] == job["seed"] == 0, f"{label}: one seed, seed 0")
            check(protocol["data_fingerprint"] == plan["expected_data_fingerprint"], f"{label}: data fingerprint")
            split = protocol["split"]
            if canonical is None:
                canonical = protocol
            check(split == canonical["split"], f"{label}: identical volume split and subject identifiers")
            check(protocol["model_config"]["cascades"] == 2, f"{label}: two cascades")
            h = pd.read_csv(run / "history.csv")
            histories[label] = h
            last = int(h.step.iloc[-1])
            check(h.step.tolist() == list(range(0, last + 1, 50)), f"{label}: consecutive logged updates")
            check((h.elapsed_seconds.diff().dropna() > 0).all(), f"{label}: increasing elapsed times")
            val = h.dropna(subset=["val_nmse"])
            check(val.step.tolist() == list(range(0, last + 1, 500)), f"{label}: validation grid")
            best = val.loc[val.val_nmse.idxmin()]
            summary_path = run / "training_summary.json"
            training = read(summary_path) if summary_path.exists() else None
            complete = bool(training and training["completed_budget"] and training["completed_steps"] == plan["steps"])
            evaluation_exists = all((run / f"eval_{s}/summary.json").exists() for s in ("train", "val", "test"))
            if complete:
                check(last == plan["steps"] and evaluation_exists, f"{label}: full budget and all evaluations")
                check(np.isclose(best.val_nmse, training["best_val_nmse"], rtol=0, atol=1e-12), f"{label}: training summary selects history minimum")
            else:
                check(not evaluation_exists, f"{label}: incomplete export, no complete evaluation set")
            width_key = "cnn_width" if family == "cnn" else "unet_width"
            row = dict(label=label, family=family, budget_m=job["target_parameters"] / 1e6,
                       parameters=env["parameters"], width=protocol["model_config"][width_key],
                       requested_steps=plan["steps"], completed_budget=complete,
                       last_logged_step=last, checkpoint_step=int(best.step),
                       best_observed_val_nmse=float(best.val_nmse),
                       final_observed_val_nmse=float(val.val_nmse.iloc[-1]),
                       training_validation_minutes=(training["elapsed_seconds_total"] if training else h.elapsed_seconds.iloc[-1]) / 60,
                       median_logged_step_seconds=float(h.step_seconds.median()),
                       peak_allocated_gpu_gib=float(h.peak_gpu_gib.max()), gpu=env["gpu"],
                       status="complete" if complete else "partial history; no held-out evaluation")
            # Algebraic counts independently verify the archived network sizes.
            if family == "cnn":
                w = row["width"]
                check(row["parameters"] == 2 * (72*w*w + 45*w + 2) + 2, f"{label}: ten-layer CNN parameter formula")
            for group in ("train", "val", "test"):
                summary_path = run / f"eval_{group}/summary.json"
                if not summary_path.exists():
                    continue
                check(complete, f"{label}/{group}: evaluated completed run")
                summary = read(summary_path)
                table = pd.read_csv(summary_path.parent / "per_volume.csv")
                check(summary["checkpoint_step"] == int(best.step), f"{label}/{group}: validation-selected checkpoint")
                check(summary["split"] == group and summary["model"] == protocol["model_config"]["kind"]
                      and summary["data_fingerprint"] == protocol["data_fingerprint"], f"{label}/{group}: evaluation identity")
                check(Path(summary["checkpoint"]).parent.name == run.name, f"{label}/{group}: evaluation run identity")
                check(set(table.volume) == set(split[group]) and len(table) == len(split[group]), f"{label}/{group}: complete volume coverage")
                check((table.sections == 24).all(), f"{label}/{group}: 24 sections each")
                check(all(table.set_index("volume").subject[v] == split["subjects"][v] for v in split[group]), f"{label}/{group}: subject IDs")
                check(np.isfinite(table.select_dtypes("number").to_numpy()).all(), f"{label}/{group}: finite values")
                for metric, value in summary["mean_per_volume"].items():
                    check(np.isclose(table[metric].mean(), value, rtol=1e-12, atol=1e-12), f"{label}/{group}: CSV mean {metric}")
                    row[f"{group}_{metric}"] = float(value)
                baseline = table.set_index("volume")[["zf_nmse", "zf_ssim", "zf_mse"]].sort_index()
                if group in baselines:
                    check(np.allclose(baseline, baselines[group], rtol=0, atol=1e-12), f"{label}/{group}: identical zero-filled baselines")
                baselines[group] = baseline
                volumes.extend(dict(label=label, family=family, budget_m=row["budget_m"], split=group, **v) for v in table.to_dict("records"))
            records.append(row)
    split = canonical["split"]
    check([len(split[s]) for s in ("train", "val", "test")] == [11, 4, 4], "11/4/4 volume split")
    check(len(set(sum((split[s] for s in ("train", "val", "test")), []))) == 19, "Disjoint volume groups")
    metadata = {v: read(INP / "cohort" / Path(v).with_suffix(".json")) for v in sum((split[s] for s in ("train", "val", "test")), [])}
    check(hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest() == canonical["data_fingerprint"], "Cohort sidecars reproduce shared data fingerprint")
    check(all(len(m["selected_indices"]) == 24 for m in metadata.values()), "24 selected sections in every volume sidecar")
    check(all(a == 4 for m in metadata.values() for a in m["effective_acceleration_relative_to_native_support"]), "Recorded effective acceleration is 4 across all sections")
    for v in split["test"]:
        check(metadata[v]["selected_indices"][12] == 130, f"{v}: preview source section 130")
    # This comparison changes widths, not the old pilot U-Net or the new RBF regularizer.
    cnn_source = (INP / "cnn/sources/models.py").read_text()
    check('dilations = [1, 2, 4, 8, 16, 32, 64, 32, 16, 1] if dilated else [1] * 10' in cnn_source,
          "CNN source has ten ordinary 3x3 layers, hence 21x21 learned-refiner receptive field")
    df, pv = pd.DataFrame(records), pd.DataFrame(volumes)
    check(len(df) == 8 and df.completed_budget.sum() == 7, "Four U-Nets and three CNNs complete; 20M CNN remains partial")
    # Check U-Net table against the supplied HTML document, not an unrelated report.
    report = (INP / "reference_unet_report.html").read_text()
    for _, row in df[df.family == "unet"].iterrows():
        check(f'{row.parameters:,}' in report and f'{row.test_nmse:.6f}' in report and f'{row.test_ssim:.6f}' in report,
              f"{row.label}: agrees with supplied report table")
    log_path = INP / "capacity-16208309_2.out"
    if log_path.exists():
        text, decoded = log_path.read_text(errors="replace"), []
        decoder = json.JSONDecoder()
        for match in re.finditer(r"(?m)^\{", text):
            try:
                decoded.append(decoder.raw_decode(text, match.start())[0])
            except json.JSONDecodeError:
                pass
        summaries = {item["split"]: item for item in decoded if isinstance(item, dict) and item.get("split") in ("train", "val", "test") and "mean_per_volume" in item}
        row = df[(df.family == "cnn") & (df.budget_m == 10)].iloc[0]
        check(set(summaries) == {"train", "val", "test"}, "Attached 10M log contains all final split evaluations")
        for group, summary in summaries.items():
            check(summary["checkpoint_step"] == row.checkpoint_step and
                  np.isclose(summary["mean_per_volume"]["nmse"], row[f"{group}_nmse"], atol=1e-12, rtol=0),
                  f"Attached 10M log agrees with archive: {group}")
    return df, pv, histories, paths, split


def configure():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.titlesize": 11, "axes.labelsize": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "white", "savefig.facecolor": "white"})


def save(fig, name, section, caption):
    fig.savefig(FIG / f"{name}.png", dpi=190, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)
    GALLERY.append(dict(name=name, section=section, caption=caption))


def capacity_axis(ax):
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 5, 10, 20], labels=["1", "5", "10", "20"])
    ax.set_xlim(.86, 23.5)
    ax.set_xlabel("Actual trainable parameters (millions)")
    ax.grid(alpha=.2)


def plot_capacity(df, families, name, section):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), constrained_layout=True)
    for ax, metric, title in zip(axes, ("nmse", "ssim"), ("Test NMSE (lower is better)", "Test SSIM (higher is better)")):
        for family in families:
            g = df[(df.family == family) & df.completed_budget].sort_values("parameters")
            ax.plot(g.parameters/1e6, g[f"test_{metric}"], marker="o" if family == "unet" else "s", color=COLORS[family], label=NAMES[family], ms=6)
        ax.set_title(title)
        capacity_axis(ax)
    fig.suptitle("20M CNN: test evaluation unavailable in supplied archive", fontsize=9, color="#666666")
    if len(families) > 1:
        axes[1].legend(loc="lower right", fontsize=8)
    save(fig, name, section, "Same two-panel design as Figure 1 of the U-Net report. Actual parameter counts; mean over the same four test volumes; validation-selected checkpoints after 20k updates. The 20M CNN has no test evaluation and is omitted, not interpolated. Sizes are approximately, rather than exactly, matched.")


def plot_validation(df, histories, comparison=False):
    if comparison:
        fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), sharey=True, constrained_layout=True)
        for ax, budget in zip(axes, [1, 5, 10, 20]):
            for _, row in df[df.budget_m == budget].iterrows():
                h = histories[row.label].dropna(subset=["val_nmse"]).query("step > 0")
                ax.plot(h.step/1000, h.val_nmse, color=COLORS[row.family], label=NAMES[row.family], ls="-" if row.completed_budget else "--")
                ax.scatter(row.checkpoint_step/1000, row.best_observed_val_nmse, color=COLORS[row.family], s=26,
                           facecolor=COLORS[row.family] if row.completed_budget else "white", zorder=4)
            ax.set(title=f"~{budget}M parameters", xlabel="Updates (thousands)", xlim=(0, 20.5))
            ax.grid(alpha=.2)
            if budget == 20:
                ax.text(.98, .95, "CNN history only\nthrough 11,550", transform=ax.transAxes, ha="right", va="top", fontsize=8, color=ORANGE)
        axes[0].set_ylabel("Validation mean-volume NMSE")
        axes[0].legend(fontsize=7, loc="upper right")
        name, section = "comparison_validation_trajectories", "comparison"
    else:
        fig, ax = plt.subplots(figsize=(9, 3.4), constrained_layout=True)
        shades = plt.cm.Oranges(np.linspace(.45, .95, 4))
        for (_, row), color in zip(df[df.family == "cnn"].sort_values("parameters").iterrows(), shades):
            h = histories[row.label].dropna(subset=["val_nmse"]).query("step > 0")
            ax.plot(h.step/1000, h.val_nmse, color=color, label=f"~{row.budget_m:g}M" + (" (partial)" if not row.completed_budget else ""), ls="-" if row.completed_budget else "--")
            ax.scatter(row.checkpoint_step/1000, row.best_observed_val_nmse, s=40, edgecolor=color,
                       facecolor=color if row.completed_budget else "white", zorder=4)
        ax.set(xlabel="Training updates (thousands)", ylabel="Validation mean-volume NMSE", xlim=(0, 20.5))
        ax.grid(alpha=.2)
        ax.legend(ncol=4, fontsize=8)
        name, section = "cnn_validation_trajectories", "cnn"
    save(fig, name, section, "Validation every 500 updates, with step zero omitted as in the original plotting code. Dots mark the minimum observed validation NMSE. The dashed 20M CNN curve is partial; its open marker is a provisional minimum, not a completed-run result.")


def plot_fit(df):
    g = df[(df.family == "cnn") & df.completed_budget].sort_values("parameters")
    fig, ax = plt.subplots(figsize=(9, 3.3), constrained_layout=True)
    for group, marker, style, color in [("train", "o", ":", BLUE), ("val", "s", "--", ORANGE), ("test", "^", "-", "#4C956C")]:
        ax.plot(g.parameters/1e6, g[f"{group}_nmse"], marker=marker, ls=style, color=color, label=group)
    capacity_axis(ax)
    ax.set_ylabel("Mean-volume NMSE\nat selected checkpoint")
    ax.legend(ncol=3)
    save(fig, "cnn_fixed_checkpoint_fit", "cnn", "Train, validation and test evaluations all use the same validation-selected checkpoint for each completed CNN. These are full-split NMSEs, not the noisy single-example training MSE logged during optimization. No 20M evaluations are available.")


def paired(pv, label_a, label_b, comparison):
    a = pv[(pv.label == label_a) & (pv.split == "test")].set_index("volume").sort_index()
    b = pv[(pv.label == label_b) & (pv.split == "test")].set_index("volume").sort_index()
    check(a.index.equals(b.index), f"{comparison}: paired test volumes")
    return [dict(comparison=comparison, volume=v, model_a=label_a, model_b=label_b,
                 nmse_reduction=float(b.loc[v, "nmse"] - a.loc[v, "nmse"]),
                 ssim_increase=float(a.loc[v, "ssim"] - b.loc[v, "ssim"])) for v in a.index]


def plot_paired(differences, names, name, section, favor):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
    for ax, field, xlabel in zip(axes, ("nmse_reduction", "ssim_increase"),
                                (f"NMSE reduction × 1,000 (positive favors {favor})", f"SSIM increase × 1,000 (positive favors {favor})")):
        for i, title in enumerate(names):
            g = differences[differences.comparison == title].sort_values("volume")
            values = g[field].to_numpy()*1000
            ax.hlines(i, values.min(), values.max(), color="#AAB4BD", lw=2)
            for j, (value, color) in enumerate(zip(values, VOLUME_COLORS)):
                ax.scatter(value, i+(j-1.5)*.065, color=color, s=32, label=f"V{j+1}" if i == 0 else None, zorder=4)
            ax.scatter(values.mean(), i, marker="D", color="#142C3D", s=35, zorder=5)
        ax.axvline(0, color="#7E8A91", ls="--", lw=1)
        ax.set_yticks(range(len(names)), names)
        ax.invert_yaxis()
        ax.set_xlabel(xlabel, fontsize=9)
        ax.grid(axis="x", alpha=.2)
    axes[1].legend(ncol=4, loc="upper center", bbox_to_anchor=(.5, 1.18), fontsize=8)
    save(fig, name, section, "Each colored dot is one paired test volume; black diamonds are arithmetic means. Ranges show observed volumes, not confidence intervals or independent-seed variability. V1–V4 use the same sorted UUID ordering throughout.")


def plot_compute(df, comparison=False):
    families = ("unet", "cnn") if comparison else ("cnn",)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7), constrained_layout=True)
    for ax, field, title in zip(axes, ("training_validation_minutes", "median_logged_step_seconds", "peak_allocated_gpu_gib"),
                               ("Training + validation (minutes)", "Median logged update (seconds)", "Peak allocated GPU memory (GiB)")):
        for family in families:
            g = df[(df.family == family) & df.completed_budget].sort_values("parameters")
            ax.plot(g.parameters/1e6, g[field], marker="o" if family == "unet" else "s", color=COLORS[family], label=NAMES[family])
        partial = df[(df.family == "cnn") & ~df.completed_budget].iloc[0]
        ax.scatter(partial.parameters/1e6, partial[field], marker="s", facecolor="white", edgecolor=ORANGE, s=45, zorder=4)
        ax.annotate("partial", (partial.parameters/1e6, partial[field]), xytext=(-4, -18), textcoords="offset points", ha="right", fontsize=8, color=ORANGE)
        capacity_axis(ax)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("Parameters (millions)", fontsize=9)
    if comparison:
        axes[1].legend(fontsize=7, loc="upper left")
    save(fig, "comparison_compute_costs" if comparison else "cnn_compute_costs", "comparison" if comparison else "cnn",
         "Recorded costs, with no performance normalization: all environments name a Tesla V100-PCIE-32GB. Filled points completed 20k updates; the open 20M CNN point summarizes only the available 11,550-update history (including partial elapsed time). Training/validation time excludes later all-split evaluations and queueing. Hardware contention and convolution algorithms can affect timing; the records are not a controlled speed benchmark.")


def plot_relative_gains(df):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), constrained_layout=True)
    for family in ("unet", "cnn"):
        g = df[(df.family == family) & df.completed_budget].sort_values("parameters")
        baseline = g.iloc[0]
        axes[0].plot(g.parameters/1e6, 100*(1-g.test_nmse/baseline.test_nmse), "o-", color=COLORS[family], label=NAMES[family])
        axes[1].plot(g.parameters/1e6, (g.test_ssim-baseline.test_ssim)*1000, "o-", color=COLORS[family], label=NAMES[family])
    for ax, title, ylabel in zip(axes, ("NMSE gain from each family's ~1M model", "SSIM gain from each family's ~1M model"),
                                ("Relative test NMSE reduction (%)", "Test SSIM increase × 1,000")):
        capacity_axis(ax)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel(ylabel)
        ax.axhline(0, lw=.8, color="#999999")
    axes[0].legend(fontsize=8)
    save(fig, "comparison_width_gains", "comparison", "Each family is normalized to its own ~1M baseline. This compares the observed benefit of width, not absolute quality: the smaller CNN starts with better held-out metrics. No 20M CNN gain can be calculated.")


def plot_previews(df, pv, paths, split):
    for i, volume in enumerate(sorted(split["test"])[:2], 1):
        for comparison in (False, True):
            specs = [("unet", 1), ("cnn", 1), ("unet", 10), ("cnn", 10)] if comparison else [("cnn", 1), ("cnn", 10)]
            fig, axes = plt.subplots(len(specs), 1, figsize=(12, len(specs)*3.1), constrained_layout=True)
            for ax, (family, budget) in zip(axes, specs):
                row = df[(df.family == family) & (df.budget_m == budget)].iloc[0]
                v = pv[(pv.label == row.label) & (pv.volume == volume) & (pv.split == "test")].iloc[0]
                p = paths[row.label] / "eval_test" / f"{Path(volume).stem}.png"
                with Image.open(p) as image:
                    ax.imshow(np.asarray(image))
                ax.axis("off")
                ax.set_title(f"V{i} | {NAMES[family]} ~{budget}M | {row.parameters:,} parameters | Volume NMSE {v.nmse:.6f}; SSIM {v.ssim:.6f}", fontsize=10)
            name = f"{'comparison' if comparison else 'cnn'}_previews_V{i}"
            save(fig, name, "comparison" if comparison else "cnn", f"V{i}: {volume}; source section 130, matching the U-Net report. Original evaluator PNGs are placed as complete rows with added row labels; the original display ranges are retained. Each row contains reference, zero-filled input, prediction and absolute error. Metrics use all 24 selected sections of the volume. CNN size previews use 1M versus 10M because 20M previews are absent.")


def tables_and_findings(df, pv):
    lookup = {(r.family, r.budget_m): r for r in df.itertuples()}
    arch_diffs, cnn_diffs, matches = [], [], []
    for budget in (1, 5, 10):
        c, u = lookup["cnn", budget], lookup["unet", budget]
        title = f"~{budget}M: CNN vs U-Net"
        d = paired(pv, c.label, u.label, title)
        arch_diffs.extend(d)
        matches.append(dict(budget_m=budget, cnn_parameters=c.parameters, unet_parameters=u.parameters,
                            parameter_difference_pct=100*(c.parameters/u.parameters-1),
                            cnn_test_nmse=c.test_nmse, unet_test_nmse=u.test_nmse,
                            cnn_relative_nmse_reduction_pct=100*(1-c.test_nmse/u.test_nmse),
                            cnn_test_ssim=c.test_ssim, unet_test_ssim=u.test_ssim,
                            cnn_ssim_increase=c.test_ssim-u.test_ssim,
                            cnn_nmse_volume_wins=sum(x["nmse_reduction"] > 0 for x in d),
                            cnn_ssim_volume_wins=sum(x["ssim_increase"] > 0 for x in d)))
    for a, b in ((5, 1), (10, 5), (10, 1)):
        cnn_diffs.extend(paired(pv, lookup["cnn", a].label, lookup["cnn", b].label, f"{a}M vs {b}M"))
    match = pd.DataFrame(matches)
    df.to_csv(TABLE / "all_models.csv", index=False)
    pv.to_csv(TABLE / "per_volume_all_splits.csv", index=False)
    match.to_csv(TABLE / "matched_architecture_comparison.csv", index=False)
    pd.DataFrame(arch_diffs).to_csv(TABLE / "architecture_paired_differences.csv", index=False)
    pd.DataFrame(cnn_diffs).to_csv(TABLE / "cnn_size_paired_differences.csv", index=False)
    partial = lookup["cnn", 20]
    findings = dict(cnn_best_nmse_budget_m=5, cnn_best_ssim_budget_m=10,
                    cnn_1_to_5_nmse_reduction_pct=100*(1-lookup["cnn", 5].test_nmse/lookup["cnn", 1].test_nmse),
                    cnn_1_to_10_nmse_reduction_pct=100*(1-lookup["cnn", 10].test_nmse/lookup["cnn", 1].test_nmse),
                    unet_1_to_10_nmse_reduction_pct=100*(1-lookup["unet", 10].test_nmse/lookup["unet", 1].test_nmse),
                    partial_cnn_20m_last_logged_step=partial.last_logged_step,
                    partial_cnn_20m_best_observed_step=partial.checkpoint_step,
                    comparison_window_steps=20000, matches=matches)
    return pd.DataFrame(arch_diffs), pd.DataFrame(cnn_diffs), match, findings


def table_html(headers, rows):
    return '<div class="tablewrap"><table><thead><tr>' + ''.join(f'<th>{html.escape(str(v))}</th>' for v in headers) + '</tr></thead><tbody>' + ''.join('<tr>'+''.join(f'<td>{html.escape(str(v))}</td>' for v in row)+'</tr>' for row in rows) + '</tbody></table></div>'


def build_gallery(df, matches, findings):
    partial = df[(df.family == "cnn") & ~df.completed_budget].iloc[0]
    sections = []
    for section, title in (("cnn", "Local CNN: recreated figures"), ("comparison", "Local CNN versus E2E-VarNet-style U-Net")):
        figures = []
        for item in GALLERY:
            if item["section"] != section:
                continue
            data = base64.b64encode((FIG / (item["name"] + '.png')).read_bytes()).decode()
            figures.append(f'<figure><h3>{html.escape(item["name"].replace("_", " "))}</h3><img src="data:image/png;base64,{data}" alt="{html.escape(item["caption"], quote=True)}"><figcaption>{html.escape(item["caption"])}</figcaption></figure>')
        sections.append(f'<section id="{section}"><h2>{title}</h2>'+''.join(figures)+'</section>')
    rows = []
    for r in df.sort_values(["family", "budget_m"]).itertuples():
        rows.append([NAMES[r.family], f"~{r.budget_m:g}M", f"{r.parameters:,}",
                     f"{r.val_nmse:.6f}" if r.completed_budget else "Unavailable",
                     f"{r.test_nmse:.6f}" if r.completed_budget else "Unavailable",
                     f"{r.test_ssim:.6f}" if r.completed_budget else "Unavailable",
                     f"{r.checkpoint_step:,}" if r.completed_budget else f"{r.checkpoint_step:,} (provisional)",
                     "20,000 complete" if r.completed_budget else f"History through {r.last_logged_step:,}"])
    match_rows = [[f"~{r.budget_m:g}M", f"{r.cnn_parameters:,}", f"{r.unet_parameters:,}", f"{r.parameter_difference_pct:+.2f}%", f"{r.cnn_relative_nmse_reduction_pct:.2f}%", f"{r.cnn_ssim_increase:+.6f}", f"{r.cnn_nmse_volume_wins}/4", f"{r.cnn_ssim_volume_wins}/4"] for r in matches.itertuples()]
    uuid_rows = [[f"V{i}", v] for i, v in enumerate(sorted(df_volume_names()), 1)]
    css = '''*{box-sizing:border-box}body{margin:0;background:#edf2f5;color:#263a46;font:16px/1.65 system-ui,sans-serif}main{max-width:1180px;margin:auto;padding:24px}section,header,nav{background:white;padding:30px;margin:20px 0;border-radius:10px}h1,h2,h3{color:#16384b;line-height:1.3}h1{font-size:29px}h2{font-size:23px}h3{font-size:18px}a{color:#176b91}nav a{margin-right:20px}figure{margin:32px 0 46px}img{display:block;max-width:100%;height:auto;margin:auto}figcaption,.small{font-size:13px;color:#5e6e78}.notice{background:#fff2df;border-left:4px solid #c56824;padding:16px}.tablewrap{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:12px}th,td{padding:10px;border-bottom:1px solid #ccd8de;text-align:left;vertical-align:top}th{background:#16384b;color:white}tbody tr:nth-child(odd){background:#f0f5f8}@media(max-width:640px){main{padding:8px}section,header,nav{padding:18px}h1{font-size:24px}}@media print{body{background:white}nav{display:none}figure{break-inside:avoid}section{padding:0}}'''
    text = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Stanford knee: local CNN and U-Net capacity figures</title><style>{css}</style></head><body><main>
    <header><h1>Stanford knee: local CNN and U-Net capacity figures</h1><p class="small">December 15, 2026 · initialization seed 0 · archived 20k-update sweeps</p>
    <p>The local CNN has better mean test NMSE and SSIM than the U-Net at the approximately matched 1M, 5M and 10M sizes in this export. The U-Net gains more from added width across the shared range. These observations do not establish that one architecture is generally superior.</p>
    <p class="notice"><strong>20M CNN is incomplete in the supplied archive.</strong> Its history ends at update {partial.last_logged_step:,}; no training summary or train/validation/test evaluations were exported. Its best observed validation NMSE is {partial.best_observed_val_nmse:.6f} at update {partial.checkpoint_step:,}. That provisional value is shown only on the partial validation curve, not as a held-out result. No missing scores are estimated.</p>
    <p>The CNN's best test NMSE is at 5M: a {findings['cnn_1_to_5_nmse_reduction_pct']:.2f}% reduction from its 1M model. Its 1M-to-10M reduction is {findings['cnn_1_to_10_nmse_reduction_pct']:.2f}%, versus {findings['unet_1_to_10_nmse_reduction_pct']:.2f}% for the U-Net. CNN test SSIM is highest at 10M; NMSE and SSIM need not rank checkpoints identically.</p></header>
    <nav><a href="#cnn">Recreated CNN figures</a><a href="#comparison">Architecture comparisons</a><a href="#tables">Numerical results</a><a href="#methods">Methods and scope</a></nav>
    {''.join(sections)}
    <section id="tables"><h2>Numerical results</h2>
    {table_html(['Family','Size','Parameters','Val NMSE','Test NMSE','Test SSIM','Selected step','Training status'], rows)}
    <h3>Matched nominal-size comparisons</h3><p>Positive NMSE reduction and SSIM increase favor the CNN. Actual counts differ by up to {matches.parameter_difference_pct.abs().max():.2f}%.</p>
    {table_html(['Size','CNN parameters','U-Net parameters','CNN count difference','CNN NMSE reduction','CNN SSIM increase','NMSE volume wins','SSIM volume wins'], match_rows)}
    <h3>Test-volume labels</h3>{table_html(['Label','Volume UUID'], uuid_rows)}</section>
    <section id="methods"><h2>Methods and scope</h2>
    <p>Both sweeps use the same Stanford cache fingerprint, fixed masks, fixed ACS sensitivity maps, 11/4/4-volume split and 24 sections per volume. They share two k-space reconstruction cascades, Adam learning rate 0.0003, batch size one, data-order seed 546, initialization seed zero, FP32/complex64 without AMP, an RSS MSE objective and validation every 500 updates. Complete runs perform 20,000 updates, with final evaluations at the minimum mean-volume validation NMSE checkpoint. This is separate from the newer 15k RBF study.</p>
    <p>The local refiner has ten ordinary 3×3 convolution layers and LeakyReLU activations; only hidden channel width varies (83, 186, 263, 372). Its 21×21 nominal receptive field describes each learned refiner, not the complete unrolled model with Fourier/data-consistency operations. The comparison family is the normalized fastMRI/E2E-VarNet-style U-Net, not the older pilot U-Net. This local CNN is not the original VN filter/RBF/tied-adjoint regularizer. Architecture differences include normalization, nonlinearities, skip paths and multiscale processing, so the comparison does not isolate receptive field alone.</p>
    <p>NMSE is computed per volume from summed squared error divided by reference energy over selected sections. SSIM averages section scores using the reference-volume maximum as data range. Plotted aggregates give each of the four test volumes equal weight. Previews use the evaluator's original display scaling (reference-section 99.5th percentile; absolute error capped at 20% of that value); quantitative predictions were not clipped. Without raw arrays, previews cannot supply new quantitative metrics.</p>
    <p>There is one initialization seed and four previously inspected test volumes. Per-volume differences describe this cohort; they are not seed uncertainty or confirmatory statistical evidence. There is no finished 20M CNN comparison, no RBF result here, and no complete reproduction of either published VarNet training setup. A same-size CNN advantage in this pilot does not support claiming that adding a U-Net is the cause of a large improvement.</p>
    <p>All source hashes, protocols, validation minima, evaluation checkpoint identities, per-volume means and zero-filled baselines were audited. The full audit and machine-readable tables accompany these figures. Checkpoints were not loaded, no models were trained, and the supplied U-Net report was not modified.</p></section>
    </main></body></html>'''
    (OUT / "Stanford_Local_CNN_vs_UNet_Figures_2026-12-15.html").write_text(text)


def df_volume_names():
    protocol = next((INP / "cnn").glob("local_1m*/protocol.json"))
    return read(protocol)["split"]["test"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("cnn-archive", "unet-inputs", "cnn-sources", "reference-report", "log"):
        parser.add_argument("--"+option, type=Path)
    args = parser.parse_args()
    for folder in (OUT, FIG, TABLE):
        folder.mkdir(parents=True, exist_ok=True)
    import_inputs(args)
    df, pv, histories, paths, split = audit()
    ad, sd, matches, findings = tables_and_findings(df, pv)
    configure()
    plot_capacity(df, ("cnn",), "cnn_capacity_curves", "cnn")
    plot_validation(df, histories)
    plot_fit(df)
    plot_paired(sd, ["5M vs 1M", "10M vs 5M", "10M vs 1M"], "cnn_paired_size_differences", "cnn", "larger")
    plot_compute(df)
    plot_capacity(df, ("unet", "cnn"), "comparison_capacity_curves", "comparison")
    plot_validation(df, histories, comparison=True)
    plot_paired(ad, [f"~{b}M: CNN vs U-Net" for b in (1, 5, 10)], "comparison_paired_test_differences", "comparison", "CNN")
    plot_compute(df, comparison=True)
    plot_relative_gains(df)
    plot_previews(df, pv, paths, split)
    build_gallery(df, matches, findings)
    summary = dict(findings=findings, checks_passed=len(CHECKS), checks=CHECKS,
                   figures=GALLERY, provenance=read(INP / "provenance.json"),
                   missing_data=["20M CNN final training summary and train/val/test evaluations"],
                   scope="One seed; four test volumes; 20k-update archived sweeps; no RBF results")
    (OUT / "analysis_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(dict(checks_passed=len(CHECKS), figures=len(GALLERY), output=str(OUT), findings=findings), indent=2))


if __name__ == "__main__":
    main()
