"""Evaluate a frozen checkpoint on train, val or test; paired-volume metrics."""
import argparse
import csv
import json
import os
from pathlib import Path

from runtime import CPU_THREADS

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from data import KneeDataset, to_device
from models import PilotVarNet
from physics import rss


def volume_metrics(target, prediction):
    # Smoke testing only imports save_preview; it does not need SciPy/SSIM.
    from skimage.metrics import structural_similarity
    error = prediction.astype(np.float64) - target
    nmse = np.sum(error ** 2) / max(np.sum(target.astype(np.float64) ** 2), 1e-30)
    data_range = max(float(target.max()), 1e-12)
    ssim = np.mean([structural_similarity(t, p, data_range=data_range)
                    for t, p in zip(target, prediction)])
    return {"nmse": float(nmse), "ssim": float(ssim), "mse": float(np.mean(error ** 2))}


def save_preview(target, zf, prediction, path, title):
    fig, axes = plt.subplots(1, 4, figsize=(12, 3), constrained_layout=True)
    maximum = max(float(np.quantile(target, 0.995)), 1e-12)
    for ax, image, label in zip(axes, [target, zf, prediction, np.abs(prediction - target)],
                                 ["Reference RSS", "Zero-filled RSS", "Prediction", "Absolute error"]):
        ax.imshow(image, cmap="gray" if label != "Absolute error" else "magma",
                  vmin=0, vmax=maximum if label != "Absolute error" else 0.2 * maximum)
        ax.set_title(label)
        ax.axis("off")
    fig.suptitle(title)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(CPU_THREADS)
    device = torch.device(args.device)
    if device.type == 'cuda':
        torch.cuda.set_per_process_memory_fraction(float(os.environ.get('VN_GPU_MEMORY_FRACTION', '1')), device)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    protocol = state["protocol"]
    dataset = KneeDataset(args.data_dir, protocol["split"][args.split])
    all_names = sum((protocol["split"][s] for s in ["train", "val", "test"]), [])
    if KneeDataset(args.data_dir, all_names).fingerprint() != protocol["data_fingerprint"]:
        raise ValueError("Evaluation caches differ from the training protocol")
    model = PilotVarNet(**protocol["model_config"]).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    out = args.output_dir or args.checkpoint.parent / f"eval_{args.split}"
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Evaluation directory is nonempty; choose a new output directory")
    out.mkdir(parents=True, exist_ok=True)
    groups = {}
    with torch.no_grad():
        for batch in DataLoader(dataset, batch_size=1):
            batch = to_device(batch, device)
            scale = float(batch["scale"][0])
            prediction = model(batch["y"], batch["mask"], batch["sens"])[0].cpu().numpy() * scale
            target = batch["target"][0].cpu().numpy() * scale
            zf = rss(batch["y"])[0].cpu().numpy() * scale
            if not all(np.isfinite(array).all() for array in [prediction, target, zf]):
                raise FloatingPointError("Non-finite evaluation output")
            item = groups.setdefault(batch["volume"][0], {"target": [], "prediction": [], "zf": [], "slices": []})
            for key, value in [("target", target), ("prediction", prediction), ("zf", zf),
                               ("slices", int(batch["source_slice"][0]))]:
                item[key].append(value)
    rows = []
    for name, item in sorted(groups.items()):
        target, prediction, zf = [np.stack(item[key]) for key in ["target", "prediction", "zf"]]
        metrics = volume_metrics(target, prediction)
        baseline = volume_metrics(target, zf)
        row = {"volume": name, "subject": protocol["split"]["subjects"][name],
               "sections": len(target), **metrics,
               **{f"zf_{key}": value for key, value in baseline.items()}}
        rows.append(row)
        middle = len(target) // 2
        save_preview(target[middle], zf[middle], prediction[middle], out / f"{Path(name).stem}.png",
                     f"{protocol['model_config']['kind']} | {name} | section {item['slices'][middle]}")
    with (out / "per_volume.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {"split": args.split, "checkpoint": str(args.checkpoint), "checkpoint_step": state["step"],
               "model": protocol["model_config"]["kind"], "model_config": protocol["model_config"], "volumes": len(rows),
               "subjects": len({row["subject"] for row in rows}),
               "data_fingerprint": protocol["data_fingerprint"],
               "mean_per_volume": {key: float(np.mean([row[key] for row in rows]))
                                   for key in ["nmse", "ssim", "mse", "zf_nmse", "zf_ssim"]},
               "note": "Metrics over selected sections only; SSIM data_range=reference volume maximum; "
                       "unclipped predictions; no clinical or fastMRI leaderboard claim"}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
