"""CPU runtime controls and lightweight memory reporting helpers.

The project targets a 4-core CPU-only environment with a 12 GB RAM budget.
Environment variables must be set before importing PyTorch for OpenMP/MKL
thread pools to pick them up; entry scripts should call ``set_cpu_env`` first.
``configure_cpu_threads`` then also controls PyTorch's intra/inter-op pools.
"""

from __future__ import annotations

import os
import resource
from typing import Dict, Optional

DEFAULT_THREADS = 4
DEFAULT_INTEROP_THREADS = 1
THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def set_cpu_env(
    num_threads: int = DEFAULT_THREADS,
    interop_threads: int = DEFAULT_INTEROP_THREADS,
    overwrite: bool = True,
) -> Dict[str, str]:
    """Set thread environment variables for OpenMP/MKL/BLAS backends."""
    threads = max(1, int(num_threads))
    ops = max(1, int(interop_threads))
    values = {name: str(threads) for name in THREAD_ENV_VARS}
    # OMP_NUM_THREADS controls intra-op; inter-op is mainly controlled in torch.
    values["OMP_NUM_THREADS"] = str(threads)
    for key, value in values.items():
        if overwrite or key not in os.environ:
            os.environ[key] = value
    if overwrite or "OMP_MAX_ACTIVE_LEVELS" not in os.environ:
        # Leave nesting at the default (1); recorded for reproducibility.
        os.environ.setdefault("OMP_MAX_ACTIVE_LEVELS", "1")
    return {name: os.environ.get(name, "") for name in THREAD_ENV_VARS}


def configure_cpu_threads(
    num_threads: int = DEFAULT_THREADS,
    interop_threads: int = DEFAULT_INTEROP_THREADS,
    *,
    set_env: bool = True,
) -> Dict:
    """Configure PyTorch and BLAS thread pools for bounded CPU usage.

    ``torch.set_num_interop_threads`` can only be called once before parallel
    work; RuntimeError is caught and reported when the process already set it.
    """
    requested = max(1, int(num_threads))
    cpu_count = os.cpu_count() or requested
    effective = min(requested, cpu_count) if cpu_count > 0 else requested
    if set_env:
        set_cpu_env(effective, interop_threads, overwrite=True)

    import torch

    torch.set_num_threads(effective)
    interop_note = "set"
    try:
        torch.set_num_interop_threads(max(1, int(interop_threads)))
    except RuntimeError as exc:  # already initialized by an earlier call
        interop_note = f"unchanged ({exc})"

    return {
        "requested_threads": requested,
        "effective_torch_threads": int(torch.get_num_threads()),
        "requested_interop_threads": int(interop_threads),
        "effective_interop_threads": int(torch.get_num_interop_threads()),
        "interop_status": interop_note,
        "cpu_count": cpu_count,
        "env": {name: os.environ.get(name) for name in THREAD_ENV_VARS},
        "torch_version": torch.__version__,
        "mkldnn_enabled": bool(torch.backends.mkldnn.is_available()),
    }


def cpu_runtime_info() -> Dict:
    """Return current thread/runtime settings without changing them."""
    import torch

    return {
        "torch_num_threads": int(torch.get_num_threads()),
        "torch_num_interop_threads": int(torch.get_num_interop_threads()),
        "cpu_count": os.cpu_count(),
        "env": {name: os.environ.get(name) for name in THREAD_ENV_VARS},
        "torch_version": torch.__version__,
        "mkldnn_enabled": bool(torch.backends.mkldnn.is_available()),
    }


def _page_size() -> int:
    try:
        return int(os.sysconf("SC_PAGE_SIZE"))
    except (AttributeError, ValueError, OSError):
        return 4096


def current_rss_mb() -> float:
    """Current resident set size in MiB without external dependencies."""
    try:
        with open("/proc/self/statm", "r", encoding="utf-8") as fh:
            resident_pages = int(fh.read().split()[1])
        return resident_pages * _page_size() / (1024.0 * 1024.0)
    except (FileNotFoundError, IndexError, ValueError, OSError):
        return peak_rss_mb()


def peak_rss_mb() -> float:
    """Peak resident set size in MiB for this process (Linux/macOS)."""
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports KiB; macOS reports bytes.
    import sys

    if sys.platform == "darwin":
        return usage / (1024.0 * 1024.0)
    return usage / 1024.0


def memory_snapshot() -> Dict[str, float]:
    return {
        "current_rss_mb": round(current_rss_mb(), 1),
        "peak_rss_mb": round(peak_rss_mb(), 1),
    }


def parse_thread_args(args) -> int:
    """Resolve thread count from CLI args or KS_THREADS environment."""
    threads = getattr(args, "threads", None)
    if threads is None:
        threads = int(os.environ.get("KS_THREADS", DEFAULT_THREADS))
    return max(1, int(threads))
