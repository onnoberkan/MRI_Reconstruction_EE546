"""Check startup settings in a fresh process with hostile inherited BLAS defaults."""
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]


class RuntimeTests(unittest.TestCase):
    def check_startup(self, requested=None, allocated="4"):
        environment = dict(os.environ, OPENBLAS_NUM_THREADS="32", OMP_NUM_THREADS="32",
                           MKL_NUM_THREADS="32", SLURM_CPUS_PER_TASK=allocated)
        environment.pop("PILOT_CPU_THREADS", None)
        if requested:
            environment["PILOT_CPU_THREADS"] = requested
        result = subprocess.run([sys.executable, "-c", "import runtime,os,json,sys; "
                                 "print(json.dumps({'threads':runtime.CPU_THREADS,"
                                 "'blas':os.environ['OPENBLAS_NUM_THREADS'],"
                                 "'numpy_loaded':'numpy' in sys.modules}))"],
                                cwd=ROOT, env=environment, text=True, capture_output=True, check=True)
        return json.loads(result.stdout)

    def test_inherited_32_threads_are_overridden_before_numerical_imports(self):
        self.assertEqual(self.check_startup(), {"threads": 1, "blas": "1", "numpy_loaded": False})

    def test_explicit_request_is_capped_by_slurm_allocation(self):
        self.assertEqual(self.check_startup("8", "2"),
                         {"threads": 2, "blas": "2", "numpy_loaded": False})


if __name__ == "__main__":
    unittest.main()
