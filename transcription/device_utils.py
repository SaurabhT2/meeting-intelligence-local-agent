"""Resolve the compute device and compute type for the engine."""

from __future__ import annotations

from dataclasses import dataclass

from transcription.environment_check import EnvironmentReport


@dataclass(frozen=True)
class DeviceInfo:
    device: str  # "cuda" or "cpu"
    compute_type: str  # e.g. "float16", "int8_float16", "int8"
    gpu_name: str | None = None
    vram_mb: int | None = None
    was_auto_fallback: bool = False  # downgraded from cuda to cpu after a failed init


def resolve_device(
    requested_device: str,
    requested_compute_type: str | None,
    report: EnvironmentReport,
) -> DeviceInfo:
    """`requested_device` is "auto", "cuda" or "cpu". An explicit "cuda" without a GPU must
    already have been rejected as fatal by `run_environment_check`."""
    use_cuda = requested_device == "cuda" or (requested_device == "auto" and report.cuda_detected)
    if use_cuda:
        return DeviceInfo(
            device="cuda",
            compute_type=requested_compute_type or "float16",
            gpu_name=report.gpu_name or "NVIDIA GPU (name unavailable)",
            vram_mb=report.vram_mb,
        )
    return DeviceInfo(device="cpu", compute_type=requested_compute_type or "int8")


def cpu_fallback(compute_type: str | None = None) -> DeviceInfo:
    """CPU configuration to use after a failed CUDA initialization."""
    return DeviceInfo(device="cpu", compute_type=compute_type or "int8", was_auto_fallback=True)
