"""Tiny CPU fixtures: frozen plan -> native preflight -> interrupted/resumed
training -> all-split evaluation -> capacity summary. Never uses MRI results.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime import CPU_THREADS
from data import KneeDataset
from test_core import write_converted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=["fastmri", "pilot", "local"], default="fastmri")
    options = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="knee-capacity-check-") as directory:
        folder = Path(directory)
        raw, cache = folder / "raw", folder / "cache"
        raw.mkdir()
        for index in range(6):
            write_converted(raw / f"subject_{index}.h5", seed=index)
        env = dict(os.environ, MPLCONFIGDIR=str(folder / "mpl"))
        def run(script, *args):
            subprocess.run([sys.executable, str(ROOT / script), *map(str, args)],
                           check=True, cwd=ROOT, env=env)
        run("prepare.py", "--input", raw, "--output-dir", cache, "--slices", 2, "--acs-lines", 4)
        split_path = folder / "split.json"
        run("make_split.py", "--data-dir", cache, "--output", split_path)
        split = json.loads(split_path.read_text())
        names = sum((split[s] for s in ("train", "val", "test")), [])
        fingerprint = KneeDataset(cache, names).fingerprint()
        plan_path = folder / "study/plan.json"
        run("capacity_sweep.py", "plan", "--family", options.family,
            "--budgets", 0.02, 0.06, "--steps", 3,
            "--max-hours", 0.000001, "--data-dir", cache, "--split-file", split_path,
            "--data-fingerprint", fingerprint, "--output", plan_path)
        plan = json.loads(plan_path.read_text())
        for index, job in enumerate(plan["jobs"]):
            args = ["run", "--plan", plan_path, "--index", index, "--device", "cpu", "--workers", 0,
                    "--smoke-steps", 2]
            run("capacity_sweep.py", *args)
            run_dir = Path(job["run_dir"])
            assert not json.loads((run_dir / "training_summary.json").read_text())["completed_budget"]
            assert not (run_dir / "eval_test").exists()
            for _ in range(2):
                run("capacity_sweep.py", *args, "--resume")
            summary = json.loads((run_dir / "training_summary.json").read_text())
            assert summary["completed_budget"] and summary["completed_steps"] == 3
            evaluations = [json.loads((run_dir / f"eval_{s}/summary.json").read_text())
                           for s in ("train", "val", "test")]
            assert len({e["checkpoint_step"] for e in evaluations}) == 1
            # A resumed already-complete task must preserve all completed evaluations.
            before = (run_dir / "eval_test/summary.json").read_bytes()
            run("capacity_sweep.py", *args, "--resume")
            assert before == (run_dir / "eval_test/summary.json").read_bytes()
        run("capacity_sweep.py", "summarize", "--plan", plan_path)
        assert (folder / "study/comparison/capacity_curves.png").is_file()
        comparison = json.loads((folder / "study/comparison/summary.json").read_text())
        assert comparison["family"] == options.family
        if options.family == "local":
            assert [r["width"] for r in comparison["runs"]] == [j["model_config"]["cnn_width"]
                                                               for j in plan["jobs"]]
        print(f"CAPACITY INTEGRATION PASS ({options.family})")


if __name__ == "__main__":
    main()
