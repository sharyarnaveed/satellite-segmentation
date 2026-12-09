"""Keep our jobs small on the shared DGX: low CPU priority, few threads, capped GPU memory.

Call apply_cpu_limits() at the very top of a script (before numpy/torch are imported),
and get_device() when a GPU is needed.
"""
import os

import config


def apply_cpu_limits():
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, str(config.MAX_THREADS))
    try:
        os.nice(config.NICE_LEVEL)
    except OSError:
        pass


def get_device(mem_limit_gb=config.GPU_MEM_LIMIT_GB, min_free_gb=config.GPU_MIN_FREE_GB):
    """Return a torch device with the GPU memory cap applied (falls back to CPU)."""
    import torch
    torch.set_num_threads(config.MAX_THREADS)
    if not torch.cuda.is_available():
        print("GPU not available, using CPU")
        return torch.device("cpu")

    try:
        free, total = (v / 1e9 for v in torch.cuda.mem_get_info())
    except RuntimeError as e:   # e.g. the shared machine is out of memory: CUDA can't even start
        raise RuntimeError("GPU can't start (the machine is out of memory, others are busy). "
                           f"Try later. CUDA said: {str(e).splitlines()[0]}") from None
    if free < min_free_gb:
        raise RuntimeError(f"Only {free:.1f} GB free on the machine (need {min_free_gb} GB). "
                           "Others are busy; try later or lower GPU_MEM_LIMIT_GB in config.py.")
    torch.cuda.set_per_process_memory_fraction(min(1.0, mem_limit_gb / total))
    print(f"GPU {torch.cuda.get_device_name(0)} | cap {mem_limit_gb} GB | "
          f"machine free {free:.1f} / {total:.1f} GB")
    return torch.device("cuda")


def get_device_or_cpu():
    """GPU if the shared machine has room, else CPU (slower, but the web app keeps working)."""
    import torch
    try:
        return get_device()
    except RuntimeError as e:
        print(f"{e}\nUsing CPU instead.")
        torch.set_num_threads(config.MAX_THREADS)
        return torch.device("cpu")
