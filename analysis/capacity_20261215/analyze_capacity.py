"""Audit archived results and produce reproducible tables/figures; never trains.

Extract the supplied archive into ./inputs, then run with numpy, pandas,
matplotlib and Pillow installed. All paths are relative to this script.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/ee546-mpl")
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--archive", type=Path, default=ROOT / "capacity_report_20261215.tar.gz",
                    help="Original archive for provenance hashing; defaults beside this script")
args = parser.parse_args()
if not args.archive.is_file():
    parser.error("Original archive missing; provide --archive /path/to/capacity_report_20261215.tar.gz")
INPUT = ROOT / "inputs"
OUT = ROOT / "outputs"
FIG = OUT / "figures"
TABLE = OUT / "tables"
for path in (OUT, FIG, TABLE):
    path.mkdir(parents=True, exist_ok=True)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def check(condition, message):
    if not condition:
        raise AssertionError(message)
    checks.append(message)


checks, rows, paired_rows, histories, paths = [], [], [], {}, {}
split = read(INPUT / "data/split_19vol_seed546.json")
all_names = sum((split[s] for s in ("train", "val", "test")), [])
check(len(all_names) == len(set(all_names)) == 19, "19 distinct volumes; volume splits disjoint")
subject_groups = [{split["subjects"][name] for name in split[s]} for s in ("train", "val", "test")]
check(not any(a & b for i, a in enumerate(subject_groups) for b in subject_groups[i+1:]),
      "Recorded subject identifiers are disjoint; biological identity not independently verified")
metadata = {name: read(INPUT / "data/cache" / Path(name).with_suffix(".json")) for name in all_names}
fingerprint = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
metadata_rows = []
for group in ("train", "val", "test"):
    for name in split[group]:
        m = metadata[name]
        ratios = m["effective_acceleration_relative_to_native_support"]
        metadata_rows.append(dict(split=group, volume=name, sections=len(m["selected_indices"]),
                                  source_sections=m["source_sections"],
                                  effective_acceleration_min=min(ratios),
                                  effective_acceleration_max=max(ratios),
                                  source_sha256=m["source_sha256"]))
check(all(len(m["selected_indices"]) == 24 for m in metadata.values()), "24 selected sections per volume")
check(all(v == 4 for m in metadata.values() for v in m["effective_acceleration_relative_to_native_support"]),
      "Recorded effective acceleration is 4.0 for all 456 sections")
pd.DataFrame(metadata_rows).to_csv(TABLE / "cohort_metadata.csv", index=False)

sources = []
for family in ("fastmri",):
    plan_path = INPUT / f"runs/capacity_{family}_seed0/plan.json"
    plan = read(plan_path)
    check(plan["expected_data_fingerprint"] == fingerprint, f"{family}: sidecars reproduce planned metadata fingerprint")
    for name, digest in plan["source_sha256"].items():
        actual = sha(INPUT / name)
        check(actual == digest, f"{family}: archived source hash matches {name}")
        sources.append(dict(family=family, file=name, sha256=actual))
    for job in plan["jobs"]:
        run = plan_path.parent / Path(job["run_dir"]).name
        paths[job["label"]] = run
        p, e, t = [read(run / f"{name}.json") for name in ("protocol", "environment", "training_summary")]
        check(p["model_config"] == job["model_config"] and e["parameters"] == job["parameters"],
              f"{job['label']}: recorded model and parameter count match plan")
        for key in ("steps", "lr", "data_seed", "loss", "precision", "batch_size"):
            check(p[key] == plan[key], f"{job['label']}: protocol matches {key}")
        check(p["seed"] == job["seed"], f"{job['label']}: initialization seed matches plan")
        preflight = read(plan_path.parent / "preflight" / f"{job['label']}.json")
        check(preflight["model_config"] == job["model_config"] and preflight["parameters"] == job["parameters"]
              and len(preflight["losses"]) == 6 and np.isfinite(preflight["losses"]).all(),
              f"{job['label']}: six finite preflight updates and matching model")
        row = dict(label=job["label"], family=family, budget_m=job["target_parameters"] / 1e6,
                   parameters=e["parameters"], width=p["model_config"]["unet_width"],
                   legacy=False, run=str(run.relative_to(INPUT)))
        rows.append(row)

reference = read(INPUT / rows[0]["run"] / "protocol.json")
baseline = {}
for row in rows:
    run = paths[row["label"]]
    p, e, t = [read(run / f"{name}.json") for name in ("protocol", "environment", "training_summary")]
    h = pd.read_csv(run / "history.csv")
    histories[row["label"]] = h
    check(t["completed_budget"] and t["completed_steps"] == t["requested_steps"] == 20000,
          f"{row['label']}: completed all 20,000 updates")
    check(p["split"] == split and p["data_fingerprint"] == fingerprint,
          f"{row['label']}: split and fingerprint match supplied cohort")
    for key in ("steps", "lr", "seed", "data_seed", "loss", "precision", "batch_size"):
        check(p[key] == reference[key], f"{row['label']}: common comparison field {key}")
    check(p["model_config"]["cascades"] == 2, f"{row['label']}: two cascades")
    check(h.step.tolist() == list(range(0, 20001, 50)) and (h.elapsed_seconds.diff().dropna() > 0).all(),
          f"{row['label']}: complete ordered learning history")
    validation = h.dropna(subset=["val_nmse"])
    check(validation.step.tolist() == list(range(0, 20001, 500)), f"{row['label']}: expected validation schedule")
    best = validation.loc[validation.val_nmse.idxmin()]
    row.update(checkpoint_step=int(best.step), best_val_nmse=float(best.val_nmse),
               final_val_nmse=float(validation.iloc[-1].val_nmse),
               final_vs_best_val_pct=float(100 * (validation.iloc[-1].val_nmse / best.val_nmse - 1)),
               training_validation_seconds=t["elapsed_seconds_total"],
               median_logged_step_seconds=float(h.step_seconds.median()),
               peak_allocated_gpu_gib=float(h.peak_gpu_gib.max()), gpu=e["gpu"],
               seed=p["seed"], completed_steps=t["completed_steps"])
    for group in ("train", "val", "test"):
        directory = run / f"eval_{group}"
        if not directory.exists():
            check(row["legacy"] and group != "test", f"{row['label']}: legacy {group} evaluation absent, kept missing")
            continue
        summary = read(directory / "summary.json")
        table = pd.read_csv(directory / "per_volume.csv")
        check(summary["split"] == group and summary["model"] == p["model_config"]["kind"]
              and summary["data_fingerprint"] == fingerprint, f"{row['label']}/{group}: evaluation identity matches")
        check(summary["checkpoint_step"] == int(best.step)
              and Path(summary["checkpoint"]).name == "best.pt"
              and Path(summary["checkpoint"]).parent.name == run.name,
              f"{row['label']}/{group}: validation-selected checkpoint")
        check(set(table.volume) == set(split[group]) and len(table) == len(split[group])
              and (table.sections == 24).all(), f"{row['label']}/{group}: complete per-volume coverage")
        check(all(table.set_index("volume").subject[n] == split["subjects"][n] for n in split[group]),
              f"{row['label']}/{group}: recorded subject IDs match")
        check(np.isfinite(table.select_dtypes(include=[np.number]).to_numpy()).all(),
              f"{row['label']}/{group}: finite CSV values")
        for metric, value in summary["mean_per_volume"].items():
            check(np.isclose(table[metric].mean(), value, rtol=1e-12, atol=1e-12),
                  f"{row['label']}/{group}: summary mean agrees with CSV {metric}")
            row[f"{group}_{metric}"] = float(table[metric].mean())
        zf = table.set_index("volume")[["zf_nmse", "zf_ssim"]].sort_index()
        if group in baseline:
            check(np.allclose(zf.to_numpy(), baseline[group].to_numpy(), rtol=0, atol=1e-12),
                  f"{row['label']}/{group}: zero-filled baselines agree")
        baseline[group] = zf
        paired_rows.extend(dict(label=row["label"], family=row["family"], split=group, **r)
                           for r in table.to_dict("records"))
    if not row["legacy"]:
        comp = pd.read_csv(run.parent / "comparison/capacity_metrics.csv").set_index("label").loc[row["label"]]
        check(all(np.isclose(comp[k], row[k], rtol=1e-12, atol=1e-12)
                  for k in ("parameters", "checkpoint_step", "train_nmse", "val_nmse", "test_nmse", "test_ssim")),
              f"{row['label']}: supplied capacity comparison agrees with underlying files")

df = pd.DataFrame(rows)
df["training_validation_minutes"] = df.training_validation_seconds / 60
df["val_minus_train_nmse"] = df.val_nmse - df.train_nmse
df.to_csv(TABLE / "all_models.csv", index=False)
pv = pd.DataFrame(paired_rows)
pv.to_csv(TABLE / "per_volume_all_splits.csv", index=False)
pd.DataFrame(sources).to_csv(TABLE / "source_hashes.csv", index=False)


def label(family, budget):
    return df[(df.family == family) & (df.budget_m == budget)].iloc[0].label


specs = [
    ("5M vs 1M", label("fastmri", 5), label("fastmri", 1)),
    ("10M vs 5M", label("fastmri", 10), label("fastmri", 5)),
    ("20M vs 10M", label("fastmri", 20), label("fastmri", 10)),
    ("20M vs 1M", label("fastmri", 20), label("fastmri", 1)),
]
contrasts, differences = [], []
for title, a, b in specs:
    x = pv[(pv.label == a) & (pv.split == "test")].set_index("volume").sort_index()
    y = pv[(pv.label == b) & (pv.split == "test")].set_index("volume").sort_index()
    dx = x.nmse - y.nmse
    ds = x.ssim - y.ssim
    contrasts.append(dict(comparison=title, model_a=a, model_b=b,
                          nmse_difference_mean=float(dx.mean()), nmse_difference_min=float(dx.min()),
                          nmse_difference_max=float(dx.max()), nmse_wins=int((dx < 0).sum()),
                          relative_mean_nmse_reduction_pct=float(100 * (1 - x.nmse.mean()/y.nmse.mean())),
                          ssim_difference_mean=float(ds.mean()), ssim_difference_min=float(ds.min()),
                          ssim_difference_max=float(ds.max()), ssim_wins=int((ds > 0).sum())))
    differences.extend(dict(comparison=title, volume=n, nmse_difference=float(dx[n]),
                            ssim_difference=float(ds[n])) for n in x.index)
pd.DataFrame(contrasts).to_csv(TABLE / "paired_contrasts.csv", index=False)
pd.DataFrame(differences).to_csv(TABLE / "paired_differences.csv", index=False)

from plot_capacity import make_figures
make_figures(df, pv, histories, split, differences, specs, FIG)

code_hashes = {r["file"]: r["sha256"] for r in sources}
archive = args.archive
summary = dict(date="2026-12-15", archive_name=archive.name,
               archive_sha256=sha(archive),
               metadata_fingerprint=fingerprint, checks_passed=len(checks), checks=checks,
               source_hashes=code_hashes, models=json.loads(df.to_json(orient="records", double_precision=15)),
               contrasts=contrasts, split=split, cohort=metadata_rows,
               notes=["Four E2E-VarNet-style U-Net sizes only; underlying model identifier is fastmri_unet.",
                      "One seed, 11/4/4 volumes, 24 selected sections per volume.",
                      "No weights or floating-point MRI/prediction tensors supplied; metrics not independently rerun.",
                      "Nine archived source files match the selected capacity plan hashes.",
                      "Paired volume ranges are descriptive, not confidence intervals."])
(OUT / "analysis_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
(OUT / "audit_checks.txt").write_text("\n".join(checks)+"\n")
print(json.dumps({"checks_passed": len(checks), "models": len(df), "per_volume_rows": len(pv),
                  "contrasts": contrasts, "output": str(OUT)}, indent=2))
