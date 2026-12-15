"""One-volume correctness/overfit/timing check. NOT a generalization experiment."""
import argparse
import gc
import json
from pathlib import Path
import time

from runtime import CPU_THREADS

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from data import KneeDataset
from evaluate import save_preview
from models import PilotVarNet, count_parameters
from physics import fft2c, ifft2c, reduce, expand, rss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/smoke"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--unet-width", type=int, default=8)
    parser.add_argument("--cascades", type=int, default=2)
    args = parser.parse_args()
    if args.steps < 5:
        parser.error("Use at least five steps")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("Use an empty output directory")
    torch.set_num_threads(CPU_THREADS)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable: inspect your environment and Slurm GPU allocation")
    files = sorted(path.name for path in args.data_dir.glob("*.h5"))
    if not files:
        parser.error("No prepared .h5 caches")
    data = KneeDataset(args.data_dir, [files[0]])
    sample = data[len(data) // 2]
    y, mask, sens, target = [sample[key][None].to(device) for key in ["y", "mask", "sens", "target"]]
    if min(y.shape[-2:]) < 16:
        raise ValueError("Four-level U-Net requires H,W >=16")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.testing.assert_close(fft2c(ifft2c(y)), y, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(sens.abs().square().sum(1), torch.ones_like(target), rtol=1e-4, atol=1e-4)
    probe = torch.complex(torch.randn_like(target), torch.randn_like(target))
    torch.testing.assert_close(reduce(expand(probe, sens), sens), probe, rtol=1e-4, atol=1e-4)
    report = {"purpose": "same-section overfit and timing only; no held-out claim",
              "volume": sample["volume"], "source_slice": sample["source_slice"],
              "input_shape": list(y.shape), "torch": torch.__version__, "cpu_threads": CPU_THREADS,
              "cuda_runtime": torch.version.cuda, "device": str(device),
              "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
              "gpu_memory_gib": torch.cuda.get_device_properties(device).total_memory / 2**30
              if device.type == "cuda" else None, "models": {}}
    zf = rss(y)[0].cpu().numpy()
    fig, axes = plt.subplots(1, 3, figsize=(10, 3), constrained_layout=True)
    for ax, image, title in zip(axes, [target[0].cpu().numpy(), zf, mask[0, 0].cpu().numpy()],
                                ["Reference RSS", "Zero-filled RSS", "Acquisition mask"]):
        ax.imshow(image, cmap="gray")
        ax.set_title(title)
        ax.axis("off")
    fig.savefig(args.output_dir / "input_check.png", dpi=140)
    plt.close(fig)
    failures = []
    for kind in ["local", "dilated", "unet"]:
        torch.manual_seed(0)
        model = PilotVarNet(kind, args.cascades, args.unet_width).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            initial = float((model(y, mask, sens) - target).square().mean())
        losses, timings = [], []
        for step in range(args.steps):
            if device.type == "cuda":
                torch.cuda.synchronize()
            tick = time.monotonic()
            optimizer.zero_grad(set_to_none=True)
            output = model(y, mask, sens)
            loss = (output - target).square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite {kind} loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
            if device.type == "cuda":
                torch.cuda.synchronize()
            timings.append(time.monotonic() - tick)
            losses.append(float(loss.detach()))
        with torch.no_grad():
            output = model(y, mask, sens)
            final = float((output - target).square().mean())
        if final >= initial:
            failures.append(kind)
        time_per_step = float(np.median(timings[min(5, len(timings) // 2):]))
        report["models"][kind] = {"parameters": count_parameters(model), "initial_mse": initial,
                                 "final_mse": final, "loss_decreased": final < initial,
                                 "median_step_seconds": time_per_step,
                                 "estimated_5000_step_training_hours": time_per_step * 5000 / 3600,
                                 "timing_note": "same cached section, excludes disk IO, validation and queue",
                                 "peak_allocated_gpu_gib": torch.cuda.max_memory_allocated() / 2**30
                                 if device.type == "cuda" else 0, "losses": losses}
        save_preview(target[0].cpu().numpy(), zf, output[0].detach().cpu().numpy(),
                     args.output_dir / f"{kind}_overfit.png", f"{kind}: same-section smoke test only")
        print(json.dumps({kind: {k: v for k, v in report["models"][kind].items() if k != "losses"}}), flush=True)
        del model, optimizer, output, loss
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    report["passed"] = not failures
    (args.output_dir / "smoke_report.json").write_text(json.dumps(report, indent=2) + "\n")
    if failures:
        raise SystemExit(f"Loss did not decrease for {failures}; inspect inputs/curves before training")
    print(f"PASS: operator checks, finite gradients, and loss decrease for all refiners. See {args.output_dir}")


if __name__ == "__main__":
    main()
