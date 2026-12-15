"""Exercise preparation -> split -> train/resume -> evaluate -> summarize on CPU.

Synthetic fixtures validate software only. They are never mixed into knee data.
Run from the experiment root: python tests/integration_check.py
"""
import json
import csv
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from test_core import write_converted


def main():
    folder = Path(tempfile.mkdtemp(prefix="stanford-knee-integration-"))
    raw, cache = folder / "raw", folder / "cache"
    raw.mkdir()
    for i in range(6):
        write_converted(raw / f"subject_{i}.h5", seed=i)
    environment = dict(os.environ, MPLCONFIGDIR=str(folder / "mpl"), OMP_NUM_THREADS="2")
    def run(script, *args):
        subprocess.run([sys.executable, str(ROOT / script), *map(str, args)],
                       cwd=ROOT, env=environment, check=True)
    run("prepare.py", "--input", raw, "--output-dir", cache, "--slices", 2, "--acs-lines", 4)
    run("make_split.py", "--data-dir", cache, "--output", folder / "split.json")
    for kind in ["local", "dilated", "unet"]:
        run_dir = folder / kind
        shared = ["--model", kind, "--data-dir", cache, "--split-file", folder / "split.json",
                  "--run-dir", run_dir, "--device", "cpu", "--workers", 0, "--steps", 12,
                  "--validate-every", 6, "--log-every", 6, "--unet-width", 2]
        if kind == "local":
            run("train.py", *shared, "--max-hours", 0.000001)
            partial = json.loads((run_dir / "training_summary.json").read_text())
            assert not partial["completed_budget"]
            run("train.py", *shared, "--max-hours", 0.1, "--resume", run_dir / "last.pt")
        else:
            run("train.py", *shared, "--max-hours", 0.1)
        result = json.loads((run_dir / "training_summary.json").read_text())
        assert result["completed_budget"] and result["completed_steps"] == 12
        with (run_dir / "history.csv").open() as handle:
            times = [float(row["elapsed_seconds"]) for row in csv.DictReader(handle)]
        assert times == sorted(times), "Resume must preserve cumulative time ordering"
        run("evaluate.py", "--checkpoint", run_dir / "best.pt", "--data-dir", cache,
            "--device", "cpu", "--split", "test")
    run("summarize.py", "--runs", folder / "local", folder / "dilated", folder / "unet",
        "--output-dir", folder / "comparison")
    run("smoke.py", "--data-dir", cache, "--output-dir", folder / "smoke", "--device", "cpu",
        "--steps", 30)
    print(f"INTEGRATION PASS: {folder}")


if __name__ == "__main__":
    main()
