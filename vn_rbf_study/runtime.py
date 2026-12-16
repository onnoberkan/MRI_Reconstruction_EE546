"""Set conservative CPU thread limits BEFORE importing numerical libraries.

Direct shell commands do not source slurm/common.sh. Override inherited BLAS
defaults (often 32) and allow an explicit PILOT_CPU_THREADS request, capped by
the Slurm CPU allocation. This changes no process limits or user configuration.
"""
import os


def configure_cpu_threads():
    try:
        requested = int(os.environ.get("PILOT_CPU_THREADS", "1"))
        allocated = int(os.environ.get("SLURM_CPUS_PER_TASK", str(requested)))
    except ValueError as exc:
        raise ValueError("PILOT_CPU_THREADS and SLURM_CPUS_PER_TASK must be integers") from exc
    if min(requested, allocated) < 1:
        raise ValueError("CPU thread counts must be positive")
    count = min(requested, allocated)
    for key in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"]:
        os.environ[key] = str(count)
    return count


CPU_THREADS = configure_cpu_threads()
