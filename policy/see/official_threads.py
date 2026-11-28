"""Bound the CPU pools used by perception inside the threaded HTTP runtime."""
import os
import sys


def configure_environment():
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name]="1"


def bound_loaded_pools(cv2):
    cv2.setNumThreads(max(1,min(4,cv2.getNumThreads())))
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        limiter=None
    else:
        limiter=threadpool_limits(limits=1)
    torch=sys.modules.get("torch")
    if torch is not None:
        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            # Torch allows interop configuration once, before any parallel work.
            pass
    return limiter
