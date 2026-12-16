"""Capacity sweep invariants, normalized refiner behavior and Slurm signal forwarding."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime import CPU_THREADS

import torch

from capacity_sweep import ROOT, load_plan, model_config_for_width, nearest_width, parameter_count
from fastmri_refiner import FastMRIRefiner
from models import PilotVarNet, count_parameters


class CapacityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(CPU_THREADS)

    def test_total_budgets_use_nearest_integer_width_and_include_all_cascades(self):
        for kind in ("unet", "fastmri_unet", "local"):
            for target in (1_000_000, 5_000_000, 10_000_000, 20_000_000):
                width, actual = nearest_width(kind, target, 2)
                with torch.device("meta"):
                    model = PilotVarNet(**model_config_for_width(kind, width, 2))
                self.assertEqual(count_parameters(model), actual)
                self.assertLess(abs(actual / target - 1), 0.05)
                self.assertEqual(actual, sum(count_parameters(c) for c in model.cascades))
                for neighbor in (max(1, width - 1), width + 1):
                    self.assertLessEqual(abs(actual - target), abs(parameter_count(kind, neighbor, 2) - target))
        # Reference configuration: 12 refiners, width 18, four pooling levels.
        self.assertEqual(parameter_count("fastmri_unet", 18, 12), 29_452_068)
        self.assertEqual(parameter_count("unet", 8, 2), 982_150)

    def test_explicit_local_width_preserves_architecture_and_legacy_loading(self):
        legacy = PilotVarNet("local")
        self.assertEqual(legacy.cnn_width, 82)
        self.assertEqual(count_parameters(legacy), 975_642)
        self.assertNotIn("cnn_width", legacy.config)
        restored = PilotVarNet(**legacy.config)
        restored.load_state_dict(legacy.state_dict())
        for width in (1, 83, 186, 263, 372, 600):
            with torch.device("meta"):
                model = PilotVarNet("local", cnn_width=width)
            self.assertEqual(count_parameters(model), 2 * (72 * width**2 + 45 * width + 3))
            self.assertEqual(model.cnn_width, width)
            for cascade in model.cascades:
                convolutions = [m for m in cascade.refiner.modules() if isinstance(m, torch.nn.Conv2d)]
                self.assertEqual(len(convolutions), 10)
                self.assertTrue(all(m.kernel_size == (3, 3) and m.dilation == (1, 1)
                                    for m in convolutions))
            with torch.device("meta"):
                restored = PilotVarNet(**model.config)
            restored.load_state_dict(model.state_dict())
        for kind, width in (("unet", 4), ("fastmri_unet", 4), ("local", 0)):
            with self.assertRaises(ValueError):
                PilotVarNet(kind, cnn_width=width)

    def test_largest_local_model_has_finite_forward_and_backward(self):
        torch.manual_seed(1)
        width, expected = nearest_width("local", 20_000_000, 2)
        model = PilotVarNet(**model_config_for_width("local", width, 2))
        sens = torch.ones(1, 2, 32, 32, dtype=torch.complex64) / 2**0.5
        y = torch.randn(1, 2, 32, 32, dtype=torch.complex64)
        mask = torch.zeros(1, 1, 32, 32, dtype=torch.bool)
        mask[..., ::4] = True
        output = model(y * mask, mask, sens)
        self.assertEqual(output.shape, (1, 32, 32))
        output.square().mean().backward()
        self.assertEqual(count_parameters(model), expected)
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in model.parameters()), 0)

    def test_local_plan_defaults_to_three_new_budgets_with_explicit_channels(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "plan.json"
            result = subprocess.run([sys.executable, str(ROOT / "capacity_sweep.py"), "plan",
                                     "--family", "local", "--output", str(path)],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            plan = load_plan(path, verify_sources=True)
            self.assertEqual([j["target_parameters"] for j in plan["jobs"]],
                             [5_000_000, 10_000_000, 20_000_000])
            self.assertEqual([j["model_config"]["cnn_width"] for j in plan["jobs"]], [186, 263, 372])
            self.assertTrue(all(j["model_config"]["kind"] == "local" for j in plan["jobs"]))

    def test_largest_normalized_model_has_finite_forward_and_backward(self):
        torch.manual_seed(1)
        width, expected = nearest_width("fastmri_unet", 20_000_000, 2)
        model = PilotVarNet("fastmri_unet", 2, width)
        sens = torch.ones(1, 2, 32, 32, dtype=torch.complex64) / 2**0.5
        y = torch.randn(1, 2, 32, 32, dtype=torch.complex64)
        mask = torch.zeros(1, 1, 32, 32, dtype=torch.bool)
        mask[..., ::4] = True
        output = model(y * mask, mask, sens)
        self.assertEqual(output.shape, (1, 32, 32))
        output.square().mean().backward()
        self.assertEqual(count_parameters(model), expected)
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in model.parameters()), 0)

    def test_normalization_is_finite_on_constant_and_odd_inputs(self):
        model = FastMRIRefiner(width=2)
        for x in (torch.zeros(1, 2, 33, 35), torch.ones(1, 2, 32, 32), torch.randn(1, 2, 33, 35)):
            x.requires_grad_()
            output = model(x)
            self.assertEqual(output.shape, x.shape)
            self.assertTrue(torch.isfinite(output).all())
            output.square().mean().backward()
            self.assertTrue(torch.isfinite(x.grad).all())

    def test_plan_refuses_overwrite_and_detects_changed_source(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "plan.json"
            command = [sys.executable, str(ROOT / "capacity_sweep.py"), "plan", "--output", str(path)]
            first = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(first.returncode, 0, first.stderr)
            before = path.read_bytes()
            second = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(second.returncode, 0)
            self.assertEqual(before, path.read_bytes())
            plan = load_plan(path, verify_sources=True)
            self.assertEqual(len(plan["jobs"]), 4)
            plan["source_sha256"]["models.py"] = "changed"
            path.write_text(json.dumps(plan))
            with self.assertRaisesRegex(ValueError, "Code differs"):
                load_plan(path, verify_sources=True)

    def test_slurm_signal_reaches_child_without_killing_supervisor(self):
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / "received"
            child = ("import signal,sys,time,pathlib; "
                     "signal.signal(signal.SIGUSR1,lambda s,f: "
                     f"(pathlib.Path({str(marker)!r}).write_text('saved'),sys.exit(0))); "
                     "print('ready',flush=True); time.sleep(20)")
            parent = ("from capacity_sweep import run_command; import sys; "
                      f"run_command([sys.executable,'-c',{child!r}])")
            process = subprocess.Popen([sys.executable, "-c", parent], cwd=ROOT,
                                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            try:
                self.assertEqual(process.stdout.readline().strip(), "ready")
                os.kill(process.pid, signal.SIGUSR1)
                stdout, stderr = process.communicate(timeout=10)
                self.assertEqual(process.returncode, 0, stderr)
                self.assertEqual(marker.read_text(), "saved")
            finally:
                if process.poll() is None:
                    process.kill()
                    process.communicate()


if __name__ == "__main__":
    unittest.main()
