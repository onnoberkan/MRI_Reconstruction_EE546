"""Batch-one, FP32, fixed-step architectural pilot with resumable checkpoints."""
import argparse
import csv
import json
import os
from pathlib import Path
import platform
import signal
import time

from runtime import CPU_THREADS

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import KneeDataset, read_split, to_device
from models import PilotVarNet, count_parameters


def atomic_save(payload, path):
    partial = path.with_suffix(".pt.part")
    torch.save(payload, partial)
    os.replace(partial, path)


@torch.no_grad()
def validate(model, loader, device):
    """Equal-weight per-volume normalized MSE, measured in physical image units."""
    model.eval()
    totals = {}
    for batch in loader:
        batch = to_device(batch, device)
        pred = model(batch["y"], batch["mask"], batch["sens"])
        scale2 = float(batch["scale"][0]) ** 2
        error = float((pred - batch["target"]).square().sum()) * scale2
        energy = float(batch["target"].square().sum()) * scale2
        name = batch["volume"][0]
        old = totals.setdefault(name, [0.0, 0.0])
        old[0] += error
        old[1] += energy
    model.train()
    result = np.mean([error / max(energy, 1e-30) for error, energy in totals.values()])
    if not np.isfinite(result):
        raise FloatingPointError("Non-finite validation NMSE")
    return float(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["local", "dilated", "unet", "fastmri_unet"], required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--split-file", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--cascades", type=int, default=2)
    parser.add_argument("--unet-width", type=int, default=8)
    parser.add_argument("--cnn-width", type=int,
                        help="Explicit local/dilated CNN channels; otherwise match --unet-width")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-seed", type=int, default=546)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--validate-every", type=int, default=500)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--max-hours", type=float, default=5)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if min(args.steps, args.validate_every, args.log_every, args.cascades) < 1:
        parser.error("Step/interval/cascade counts must be positive")
    if args.max_hours <= 0 or args.workers < 0:
        parser.error("max-hours must be positive and workers nonnegative")
    torch.set_num_threads(CPU_THREADS)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. For local testing explicitly pass --device cpu.")
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    split = read_split(args.split_file, args.data_dir)
    # Validate the protocol over all groups without loading held-out target values.
    all_data = KneeDataset(args.data_dir, sum((split[s] for s in ["train", "val", "test"]), []))
    training = KneeDataset(args.data_dir, split["train"])
    validation = KneeDataset(args.data_dir, split["val"])
    model = PilotVarNet(args.model, args.cascades, args.unet_width, args.cnn_width).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    protocol = {"model_config": model.config, "steps": args.steps, "lr": args.lr,
                "seed": args.seed, "data_seed": args.data_seed,
                "data_fingerprint": all_data.fingerprint(), "split": split,
                "loss": "MSE on per-section acquired-input-normalized RSS magnitude",
                "precision": "float32/complex64; no AMP", "batch_size": 1}
    start_step, best, elapsed_prior = 0, float("inf"), 0.0
    if args.resume:
        state = torch.load(args.resume, map_location=device, weights_only=False)
        if state["protocol"] != protocol:
            raise ValueError("Resume protocol differs; use the same model/data/split/step budget/lr/seeds")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_step, best = state["step"], state["best_val_nmse"]
        elapsed_prior = float(state.get("elapsed_seconds", 0))
        torch.set_rng_state(state["torch_rng"].cpu())
        if device.type == "cuda" and state.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda_rng"]])
        if not (args.run_dir / "best.pt").exists():
            raise ValueError("Resume in the original run directory so the best checkpoint is preserved")
    elif args.run_dir.exists() and any(args.run_dir.iterdir()):
        raise FileExistsError("Run directory is nonempty; use --resume or a fresh directory")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    (args.run_dir / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    metadata = {"python": platform.python_version(), "torch": torch.__version__,
                "cuda_runtime": torch.version.cuda, "device": str(device),
                "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                "parameters": count_parameters(model), "cnn_width": model.cnn_width,
                "cpu_threads": CPU_THREADS,
                "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}}
    (args.run_dir / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2), flush=True)
    # Same deterministic example at every step for every model; resumes preserve ordering.
    order = np.random.default_rng(args.data_seed).integers(0, len(training), size=args.steps)
    loader = DataLoader(training, batch_size=1, sampler=order[start_step:].tolist(),
                        num_workers=args.workers, pin_memory=device.type == "cuda")
    val_loader = DataLoader(validation, batch_size=1, num_workers=args.workers,
                            pin_memory=device.type == "cuda")
    stop = {"requested": False}
    def handle_signal(signum, frame):
        stop["requested"] = True
    for signum in [signal.SIGTERM, signal.SIGINT, signal.SIGUSR1]:
        signal.signal(signum, handle_signal)
    started = time.monotonic()
    history_path = args.run_dir / "history.csv"
    append = history_path.exists()
    with history_path.open("a", newline="") as history:
        writer = csv.DictWriter(history, fieldnames=["step", "elapsed_seconds", "train_mse",
                                                       "val_nmse", "step_seconds", "peak_gpu_gib"])
        if not append:
            writer.writeheader()
        model.train()
        if start_step == 0:
            best = validate(model, val_loader, device)
        def checkpoint(step):
            return {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "step": step, "best_val_nmse": best, "protocol": protocol,
                    "elapsed_seconds": elapsed_prior + time.monotonic() - started,
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None}
        if start_step == 0:
            atomic_save(checkpoint(0), args.run_dir / "best.pt")
            writer.writerow({"step": 0, "elapsed_seconds": time.monotonic() - started,
                             "val_nmse": best})
            history.flush()
        completed = start_step
        for step, batch in enumerate(loader, start_step + 1):
            tick = time.monotonic()
            batch = to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(batch["y"], batch["mask"], batch["sens"])
            loss = (prediction - batch["target"]).square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at step {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            value = float(loss.detach())  # Synchronizes CUDA before timing ends.
            step_seconds = time.monotonic() - tick
            completed = step
            elapsed = time.monotonic() - started
            stopping = stop["requested"] or elapsed >= args.max_hours * 3600 or step == args.steps
            val = None
            if step % args.validate_every == 0 or stopping:
                val = validate(model, val_loader, device)
                if val < best:
                    best = val
                    atomic_save(checkpoint(step), args.run_dir / "best.pt")
                atomic_save(checkpoint(step), args.run_dir / "last.pt")
            if step % args.log_every == 0 or val is not None:
                row = {"step": step, "elapsed_seconds": elapsed_prior + time.monotonic() - started,
                       "train_mse": value, "val_nmse": val, "step_seconds": step_seconds,
                       "peak_gpu_gib": torch.cuda.max_memory_allocated() / 2**30
                       if device.type == "cuda" else 0}
                writer.writerow(row)
                history.flush()
                print(json.dumps(row), flush=True)
            if stopping:
                break
    summary = {"completed_steps": completed, "requested_steps": args.steps,
               "completed_budget": completed == args.steps, "best_val_nmse": best,
               "elapsed_seconds_this_session": time.monotonic() - started,
               "elapsed_seconds_total": elapsed_prior + time.monotonic() - started}
    (args.run_dir / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
