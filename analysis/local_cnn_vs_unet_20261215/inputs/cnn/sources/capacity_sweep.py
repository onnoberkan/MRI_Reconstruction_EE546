"""Plan, run and summarize frozen refiner width sweeps using the pilot pipeline.

Run `python capacity_sweep.py --help` and see CAPACITY_SWEEP.md. Nothing submits
Slurm jobs from Python. Model budgets count ALL untied cascades and DC scalars.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import signal
import subprocess
import sys
import time

from runtime import CPU_THREADS

import numpy as np
import torch

from data import KneeDataset, read_split
from models import PilotVarNet, count_parameters

ROOT = Path(__file__).resolve().parent
PILOT_FINGERPRINT = "f936b0aa3129a0da032cb45794c1ca4f76e4a9068ffacb9b64104d11ccf5538c"
FAMILIES = {"pilot": "unet", "fastmri": "fastmri_unet", "local": "local"}
SOURCE_FILES = ["capacity_sweep.py", "fastmri_refiner.py", "models.py", "train.py",
                "evaluate.py", "physics.py", "data.py", "runtime.py", "slurm/capacity.sbatch"]


def source_hashes():
    return {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in SOURCE_FILES}


def model_config_for_width(kind, width, cascades):
    if kind == "local":
        return dict(kind=kind, cascades=cascades, unet_width=8, cnn_width=width)
    return dict(kind=kind, cascades=cascades, unet_width=width)


def parameter_count(kind, width, cascades):
    # Count real modules without allocating large parameter tensors on the CPU.
    with torch.device("meta"):
        return count_parameters(PilotVarNet(**model_config_for_width(kind, width, cascades)))


def nearest_width(kind, target, cascades):
    if target <= 0 or cascades < 1:
        raise ValueError("Target and cascade count must be positive")
    # Counts are quadratic in width. Recover coefficients from actual modules,
    # choose between adjacent integer widths, then verify the selected count.
    p1, p2, p3 = [parameter_count(kind, w, cascades) for w in (1, 2, 3)]
    a = (p3 - 2 * p2 + p1) // 2
    b = p2 - p1 - 3 * a
    c = p1 - a - b
    estimate = (-b + math.sqrt(b * b + 4 * a * max(target - c, 0))) / (2 * a)
    candidates = {max(1, math.floor(estimate)), max(1, math.ceil(estimate))}
    width = min(candidates, key=lambda w: (abs(a * w * w + b * w + c - target), w))
    actual = parameter_count(kind, width, cascades)
    return width, actual


def write_new_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def make_plan(args):
    if (args.cascades < 1 or args.steps < 1 or not math.isfinite(args.lr) or args.lr <= 0
            or not math.isfinite(args.max_hours) or args.max_hours <= 0):
        raise ValueError("Cascades, steps, learning rate and hours must be positive")
    budgets = args.budgets or ([1, 5, 10, 20] if args.family == "fastmri" else [5, 10, 20])
    if any(not math.isfinite(b) or b <= 0 for b in budgets) or any(s < 0 for s in args.seeds):
        raise ValueError("Budgets must be finite/positive and seeds nonnegative")
    if len(set(budgets)) != len(budgets) or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Duplicate budgets or seeds")
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError("Plan already exists; use a new study directory")
    kind = FAMILIES[args.family]
    jobs = []
    for seed in args.seeds:
        for budget in budgets:
            target = round(budget * 1_000_000)
            width, actual = nearest_width(kind, target, args.cascades)
            label = f"{kind}_{budget:g}m_w{width}_seed{seed}"
            run_dir = output.parent / label
            if run_dir.exists():
                raise FileExistsError(f"Run directory already exists: {run_dir}")
            jobs.append({"index": len(jobs), "label": label, "seed": seed,
                         "target_parameters": target, "parameters": actual,
                         "relative_budget_error": (actual - target) / target,
                         "model_config": model_config_for_width(kind, width, args.cascades),
                         "run_dir": str(run_dir)})
    if len({(j['seed'], j['model_config'].get('cnn_width', j['model_config']['unet_width']))
            for j in jobs}) != len(jobs):
        raise ValueError("Two budgets resolve to the same width; choose more separated budgets")
    plan = {"schema": 1, "family": args.family, "source_sha256": source_hashes(),
            "data_dir": str(args.data_dir.resolve()), "split_file": str(args.split_file.resolve()),
            "expected_data_fingerprint": args.data_fingerprint,
            "steps": args.steps, "lr": args.lr, "data_seed": 546,
            "validate_every": 500, "log_every": 50, "max_hours": args.max_hours,
            "loss": "MSE on per-section acquired-input-normalized RSS magnitude",
            "selection": "minimum mean per-volume validation NMSE",
            "precision": "float32/complex64; no AMP", "batch_size": 1, "jobs": jobs}
    write_new_json(output, plan)
    print(f"Saved {output}\nIndex  model                         width  parameters    target")
    for j in jobs:
        width = j["model_config"].get("cnn_width", j["model_config"]["unet_width"])
        print(f"{j['index']:5d}  {j['label']:29s} {width:5d} "
              f"{j['parameters']:11,d} {j['target_parameters']:9,d}")
    print(f"Slurm array: 0-{len(jobs) - 1}; plan is immutable; no jobs submitted.")


def load_plan(path, verify_sources=False):
    plan = json.loads(path.read_text())
    if plan.get("schema") != 1 or not plan.get("jobs"):
        raise ValueError("Unsupported or empty capacity plan")
    if verify_sources and plan["source_sha256"] != source_hashes():
        raise ValueError("Code differs from the frozen plan. Restore that source or create a new study.")
    return plan


def check_data(plan):
    split = read_split(plan["split_file"], plan["data_dir"])
    dataset = KneeDataset(plan["data_dir"], sum((split[s] for s in ["train", "val", "test"]), []))
    if dataset.fingerprint() != plan["expected_data_fingerprint"]:
        raise ValueError("Caches do not match the plan's expected data fingerprint")
    return split


def preflight(plan, job, split, device, steps):
    """Native cached training section, actual deterministic training backend."""
    torch.set_num_threads(CPU_THREADS)
    torch.manual_seed(job["seed"])
    if device.type == "cuda":
        torch.cuda.manual_seed_all(job["seed"])
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    dataset = KneeDataset(plan["data_dir"], split["train"])
    sample = dataset[len(dataset) // 2]
    batch = {key: value[None].to(device) for key, value in sample.items() if torch.is_tensor(value)}
    model = PilotVarNet(**job["model_config"]).to(device)
    if count_parameters(model) != job["parameters"]:
        raise ValueError("Planned and actual parameter counts differ")
    optimizer = torch.optim.Adam(model.parameters(), lr=plan["lr"])
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    times, losses = [], []
    for _ in range(steps):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        prediction = model(batch["y"], batch["mask"], batch["sens"])
        loss = (prediction - batch["target"]).square().mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite preflight loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        optimizer.step()
        losses.append(float(loss.detach()))
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        times.append(time.monotonic() - start)
    return {"model_config": job["model_config"], "parameters": count_parameters(model),
            "volume": sample["volume"], "source_slice": sample["source_slice"],
            "input_shape": list(batch["y"].shape), "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "torch": str(torch.__version__), "cuda_runtime": torch.version.cuda,
            "deterministic_cudnn": device.type == "cuda", "cpu_threads": CPU_THREADS,
            "losses": losses, "median_step_seconds_after_first": statistics.median(times[1:]),
            "peak_allocated_gpu_gib": torch.cuda.max_memory_allocated(device) / 2**30
            if device.type == "cuda" else None,
            "note": "Finite native-shape training check; excludes loading/validation/checkpoints. "
                    "Not a training-time forecast or held-out result."}


def run_command(command):
    """Forward Slurm's early-stop signal while waiting for train.py to save."""
    process = subprocess.Popen(command, cwd=ROOT)
    def forward(signum, frame):
        if process.poll() is None:
            process.send_signal(signum)
    previous = {sig: signal.signal(sig, forward) for sig in
                (signal.SIGINT, signal.SIGTERM, signal.SIGUSR1)}
    try:
        code = process.wait()
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    if code:
        raise subprocess.CalledProcessError(code, command)


def run_job(args):
    plan = load_plan(args.plan, verify_sources=True)
    if not 0 <= args.index < len(plan["jobs"]):
        raise ValueError("Array index outside the frozen plan")
    job = plan["jobs"][args.index]
    run_dir = Path(job["run_dir"])
    split = check_data(plan)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; use a Slurm GPU allocation")
    smoke_path = args.plan.parent / "preflight" / f"{job['label']}.json"
    if args.smoke_only:
        if smoke_path.exists():
            raise FileExistsError(f"Preflight already exists: {smoke_path}")
        result = preflight(plan, job, split, device, args.smoke_steps)
        write_new_json(smoke_path, result)
        print(json.dumps(result, indent=2))
        return
    if args.resume:
        if not (run_dir / "last.pt").is_file():
            raise FileNotFoundError("Resume requires the original run's last.pt")
        protocol = json.loads((run_dir / "protocol.json").read_text())
        expected = {"model_config": job["model_config"], "steps": plan["steps"], "lr": plan["lr"],
                    "seed": job["seed"], "data_seed": plan["data_seed"],
                    "data_fingerprint": plan["expected_data_fingerprint"], "split": split}
        if any(protocol.get(k) != v for k, v in expected.items()):
            raise ValueError("Existing run does not match the plan; cannot resume")
    elif run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"Run exists; explicitly resume or create a new study: {run_dir}")
    # Preflight uses a separate process so it cannot retain GPU memory, change
    # training RNG state, or contaminate the optimizer used for the real run.
    if not smoke_path.exists():
        run_command([sys.executable, str(ROOT / "capacity_sweep.py"), "run", "--plan",
                        str(args.plan.resolve()), "--index", str(args.index), "--device", str(device),
                        "--smoke-only", "--smoke-steps", str(args.smoke_steps)])
    config = job["model_config"]
    command = [sys.executable, str(ROOT / "train.py"), "--model", config["kind"],
               "--cascades", str(config["cascades"]), "--unet-width", str(config["unet_width"]),
               "--data-dir", plan["data_dir"], "--split-file", plan["split_file"],
               "--run-dir", str(run_dir), "--steps", str(plan["steps"]), "--lr", str(plan["lr"]),
               "--seed", str(job["seed"]), "--data-seed", str(plan["data_seed"]),
               "--validate-every", str(plan["validate_every"]), "--log-every", str(plan["log_every"]),
               "--max-hours", str(plan["max_hours"]), "--workers", str(args.workers), "--device", str(device)]
    if "cnn_width" in config:
        command += ["--cnn-width", str(config["cnn_width"])]
    if args.resume:
        command += ["--resume", str(run_dir / "last.pt")]
    finished = run_dir / "training_summary.json"
    if not (args.resume and finished.exists() and json.loads(finished.read_text())["completed_budget"]):
        run_command(command)
    result = json.loads((run_dir / "training_summary.json").read_text())
    if not result["completed_budget"]:
        print("Budget incomplete: checkpoint saved. Resume this array index before evaluation.")
        return
    with (run_dir / "history.csv").open() as handle:
        selected = min((r for r in csv.DictReader(handle) if r["val_nmse"]),
                       key=lambda r: float(r["val_nmse"]))
    for group in ("train", "val", "test"):
        out = run_dir / f"eval_{group}"
        summary = out / "summary.json"
        if summary.exists():
            existing = json.loads(summary.read_text())
            if (existing["data_fingerprint"] != plan["expected_data_fingerprint"]
                    or existing["checkpoint_step"] != int(selected["step"])
                    or existing["model"] != config["kind"] or existing["split"] != group):
                raise ValueError("Existing evaluation differs from the selected checkpoint or protocol")
            print(f"Keeping completed {summary}")
            continue
        run_command([sys.executable, str(ROOT / "evaluate.py"), "--checkpoint", str(run_dir / "best.pt"),
                        "--data-dir", plan["data_dir"], "--split", group, "--device", str(device)],
                    )


def summarize(args):
    plan = load_plan(args.plan)
    rows, paired = [], []
    reference_protocol = None
    for job in plan["jobs"]:
        run = Path(job["run_dir"])
        training = json.loads((run / "training_summary.json").read_text())
        protocol = json.loads((run / "protocol.json").read_text())
        environment = json.loads((run / "environment.json").read_text())
        if not training["completed_budget"] or training["completed_steps"] != plan["steps"]:
            raise ValueError(f"Incomplete budget: {run}")
        if protocol["model_config"] != job["model_config"] or environment["parameters"] != job["parameters"]:
            raise ValueError(f"Model differs from plan: {run}")
        for key in ("steps", "lr", "data_seed", "loss", "precision", "batch_size"):
            if protocol[key] != plan[key]:
                raise ValueError(f"Run differs from plan in {key}: {run}")
        if protocol["seed"] != job["seed"] or protocol["data_fingerprint"] != plan["expected_data_fingerprint"]:
            raise ValueError(f"Seed or dataset differs from plan: {run}")
        if reference_protocol is not None and protocol["split"] != reference_protocol["split"]:
            raise ValueError("Runs use different splits")
        reference_protocol = protocol
        row = {"label": job["label"], "seed": job["seed"], "parameters": job["parameters"],
               "target_parameters": job["target_parameters"],
               "width": job["model_config"].get("cnn_width", job["model_config"]["unet_width"]),
               "training_validation_seconds": training["elapsed_seconds_total"]}
        selected_steps = set()
        for group in ("train", "val", "test"):
            summary = json.loads((run / f"eval_{group}/summary.json").read_text())
            selected_steps.add(summary["checkpoint_step"])
            if summary["data_fingerprint"] != protocol["data_fingerprint"]:
                raise ValueError("Evaluation dataset differs")
            for metric in ("nmse", "ssim"):
                row[f"{group}_{metric}"] = summary["mean_per_volume"][metric]
            with (run / f"eval_{group}/per_volume.csv").open() as handle:
                volumes = list(csv.DictReader(handle))
            if {r["volume"] for r in volumes} != set(protocol["split"][group]):
                raise ValueError("Evaluation volume names differ from split")
            paired.extend({"label": job["label"], "seed": job["seed"], "split": group, **r} for r in volumes)
        if len(selected_steps) != 1:
            raise ValueError("Train/val/test were not evaluated at the same checkpoint")
        with (run / "history.csv").open() as handle:
            history = list(csv.DictReader(handle))
        best = min((r for r in history if r["val_nmse"]), key=lambda r: float(r["val_nmse"]))
        if int(best["step"]) != next(iter(selected_steps)):
            raise ValueError("Checkpoint was not validation-selected")
        row["checkpoint_step"] = int(best["step"])
        row["peak_allocated_gpu_gib"] = max(float(r["peak_gpu_gib"]) for r in history if r["peak_gpu_gib"])
        row["val_minus_train_nmse"] = row["val_nmse"] - row["train_nmse"]
        rows.append(row)
    out = args.output_dir or args.plan.parent / "comparison"
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Comparison directory is nonempty")
    for name, data in (("capacity_metrics.csv", rows), ("per_volume.csv", paired)):
        with (out / name).open("x", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    write_new_json(out / "summary.json", {"family": plan["family"], "runs": rows,
                   "note": "Matched update budgets; differing compute. Train/val/test use the same "
                           "validation-selected checkpoint and per-volume metrics. Seeds do not add subjects. "
                           "Local CNN, legacy pilot U-Net and fastMRI-style U-Net sweeps are "
                           "different architecture families."})
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for seed in sorted({r["seed"] for r in rows}):
        group = sorted((r for r in rows if r["seed"] == seed), key=lambda r: r["parameters"])
        for ax, metric in zip(axes, ("nmse", "ssim")):
            for split, style in (("train", ":"), ("val", "--"), ("test", "-")):
                ax.plot([r["parameters"] / 1e6 for r in group], [r[f"{split}_{metric}"] for r in group],
                        marker="o", linestyle=style, label=f"{split}, seed {seed}")
            ax.set(xlabel="Total trainable parameters (millions)", ylabel=metric.upper())
            ax.grid(alpha=0.2)
            ax.legend()
    fig.suptitle(f"{plan['family']} refiner capacity sweep; {plan['steps']:,} updates")
    fig.savefig(out / "capacity_curves.png", dpi=150)
    plt.close(fig)
    print(json.dumps(rows, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    plan = subs.add_parser("plan", help="Freeze budget/width choices and source hashes; never submits")
    plan.add_argument("--family", choices=FAMILIES, default="fastmri")
    plan.add_argument("--budgets", nargs="+", type=float, help="Millions of TOTAL parameters")
    plan.add_argument("--seeds", nargs="+", type=int, default=[0])
    plan.add_argument("--cascades", type=int, default=2)
    plan.add_argument("--steps", type=int, default=20000)
    plan.add_argument("--lr", type=float, default=3e-4)
    plan.add_argument("--max-hours", type=float, default=5)
    plan.add_argument("--data-dir", type=Path, default=Path("data/cache"))
    plan.add_argument("--split-file", type=Path, default=Path("data/split_19vol_seed546.json"))
    plan.add_argument("--data-fingerprint", default=PILOT_FINGERPRINT)
    plan.add_argument("--output", type=Path, required=True)
    run = subs.add_parser("run", help="One frozen-plan task; preflight, train, then evaluate")
    run.add_argument("--plan", type=Path, required=True)
    run.add_argument("--index", type=int, required=True)
    run.add_argument("--device", default="cuda")
    run.add_argument("--workers", type=int, default=2)
    run.add_argument("--resume", action="store_true")
    run.add_argument("--smoke-only", action="store_true")
    run.add_argument("--smoke-steps", type=int, default=6)
    summary = subs.add_parser("summarize", help="Require complete matched runs; write CSVs and plots")
    summary.add_argument("--plan", type=Path, required=True)
    summary.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.action == "run" and (args.smoke_steps < 2 or args.workers < 0):
        parser.error("Need >=2 smoke updates and nonnegative workers")
    {"plan": make_plan, "run": run_job, "summarize": summarize}[args.action](args)


if __name__ == "__main__":
    main()
