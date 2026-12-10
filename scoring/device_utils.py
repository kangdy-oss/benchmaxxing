"""Device resolution and memory reporting that work on mps, cuda and cpu."""

import resource
import sys

import torch


def resolve_device(spec: str) -> str:
    """Map a config device ("auto" | "mps" | "cuda" | "cpu") to the device actually used."""
    if spec != "auto":
        return spec
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def memory_report(device: str) -> dict[str, float]:
    """Memory in MB for the given device. Returns {} if that backend is unavailable."""
    try:
        if device == "mps":
            return {
                "mps.current_allocated_memory": torch.mps.current_allocated_memory() / 2**20,
                "mps.driver_allocated_memory": torch.mps.driver_allocated_memory() / 2**20,
            }
        if device == "cuda":
            return {
                "cuda.max_memory_allocated": torch.cuda.max_memory_allocated() / 2**20,
                "cuda.max_memory_reserved": torch.cuda.max_memory_reserved() / 2**20,
            }
        # ru_maxrss is bytes on macOS, kilobytes on Linux
        maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        divisor = 2**20 if sys.platform == "darwin" else 2**10
        return {"cpu.max_rss": maxrss / divisor}
    except Exception as e:  # a backend can be built but unusable
        return {f"{device}.memory_unavailable": repr(e)}


def synchronize(device: str) -> None:
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def empty_cache(device: str) -> None:
    if device == "mps":
        torch.mps.empty_cache()
    elif device == "cuda":
        torch.cuda.empty_cache()
