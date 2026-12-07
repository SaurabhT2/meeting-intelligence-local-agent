"""Local NVIDIA GPU resource probes used by scheduler admission control."""

from __future__ import annotations

import subprocess
from collections.abc import Callable


class GpuResourceError(RuntimeError):
    """GPU telemetry is unavailable or malformed."""


def query_gpu_free_memory_mib(
    gpu_index: int = 0,
    *,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> int:
    if gpu_index < 0:
        raise ValueError("gpu_index cannot be negative.")
    try:
        result = runner(
            [
                "nvidia-smi",
                f"--id={gpu_index}",
                "--query-gpu=memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise GpuResourceError(f"nvidia-smi could not read GPU {gpu_index}: {exc}") from exc
    rows = [row.strip() for row in result.stdout.splitlines() if row.strip()]
    if len(rows) != 1:
        raise GpuResourceError(f"Expected one free-memory row for GPU {gpu_index}; received {len(rows)}.")
    try:
        free_mib = int(rows[0])
    except ValueError as exc:
        raise GpuResourceError("nvidia-smi returned a non-integer free-memory value.") from exc
    if free_mib < 0:
        raise GpuResourceError("nvidia-smi returned a negative free-memory value.")
    return free_mib
