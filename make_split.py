"""Freeze volume/subject splits before training; never split adjacent slices."""
import argparse
import json
from pathlib import Path

from runtime import CPU_THREADS

import numpy as np

from data import KneeDataset, read_split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=546)
    parser.add_argument("--subject-map", type=Path, help="JSON: cache basename -> subject ID")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Split already exists; choose a new output path to avoid changing a running experiment")
    files = sorted(path.name for path in args.data_dir.glob("*.h5"))
    subjects = (json.loads(args.subject_map.read_text()) if args.subject_map else
                {name: Path(name).stem for name in files})
    if any(name not in subjects for name in files):
        parser.error("Subject map must cover every prepared cache")
    unique = sorted({subjects[name] for name in files})
    if len(unique) < 6:
        parser.error("Need >=6 independent subjects for a pilot split. One-volume checks use smoke.py.")
    np.random.default_rng(args.seed).shuffle(unique)
    nval = max(1, round(0.2 * len(unique)))
    ntest = max(1, round(0.2 * len(unique)))
    partitions = {"val": set(unique[:nval]), "test": set(unique[nval:nval + ntest]),
                  "train": set(unique[nval + ntest:])}
    document = {name: sorted(f for f in files if subjects[f] in ids)
                for name, ids in partitions.items()}
    document.update({"seed": args.seed, "subjects": subjects,
                     "subject_assumption": "explicit subject map" if args.subject_map else
                     "one UUID/volume per subject; verify against source metadata"})
    # Validate cache protocols across all three groups before writing the split.
    KneeDataset(args.data_dir, files)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document, indent=2) + "\n")
    read_split(args.output, args.data_dir)
    print(json.dumps(document, indent=2))


if __name__ == "__main__":
    main()
