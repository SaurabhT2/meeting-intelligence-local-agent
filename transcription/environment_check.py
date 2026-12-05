"""Runtime environment inspection (Python packages, CUDA, GPU)."""

from __future__ import annotations

import platform
import subprocess
from dataclasses import dataclass, field

INSTALL_HINT = 'pip install -e ".[gpu]"'


@dataclass
class EnvironmentReport:
    python_version: str
    cuda_detected: bool
    gpu_name: str | None
    vram_mb: int | None
    faster_whisper_version: str | None
    ctranslate2_version: str | None
    warnings: list[str] = field(default_factory=list)
    fatal_errors: list[str] = field(default_factory=list)

    @property
    def is_fatal(self) -> bool:
        return bool(self.fatal_errors)


@dataclass(frozen=True)
class CudaRuntime:
    device_count: int
    supported_compute_types: list[str]


def get_backend_versions() -> tuple[str, str]:
    """(faster_whisper_version, ctranslate2_version); placeholders when not importable."""
    return _version_of("faster_whisper"), _version_of("ctranslate2")


def run_environment_check(requested_device: str) -> EnvironmentReport:
    """Collect environment facts. `requested_device` is "auto", "cuda" or "cpu"; an explicit
    "cuda" request without a usable GPU is fatal."""
    fw_version, ct2_version = get_backend_versions()
    fatal_errors = [
        f"{name} is not installed.\n      Fix: {INSTALL_HINT}"
        for name, version in (("faster-whisper", fw_version), ("ctranslate2", ct2_version))
        if version == "not installed"
    ]
    cuda_detected, warnings = _detect_cuda()
    gpu_name, vram_mb = _query_gpu(warn_to=warnings if cuda_detected else None)

    if requested_device == "cuda" and not cuda_detected and not fatal_errors:
        fatal_errors.append(
            "CUDA was requested but no CUDA-capable GPU was detected.\n"
            "      Fixes:\n"
            "        1. Run 'nvidia-smi' to confirm the GPU and driver are visible.\n"
            "        2. Install the CUDA 12 runtime libraries: "
            'pip install nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"\n'
            "        3. Make sure their bin folders are on PATH (Start-MeetingWorkspace.ps1 does this).\n"
            "        4. Or use device 'auto'/'cpu' to run without the GPU."
        )

    return EnvironmentReport(
        python_version=platform.python_version(),
        cuda_detected=cuda_detected,
        gpu_name=gpu_name,
        vram_mb=vram_mb,
        faster_whisper_version=None if fw_version == "not installed" else fw_version,
        ctranslate2_version=None if ct2_version == "not installed" else ct2_version,
        warnings=warnings,
        fatal_errors=fatal_errors,
    )


def check_cuda_runtime(compute_type: str) -> CudaRuntime:
    """Verify CTranslate2 sees a GPU that supports `compute_type`; raise RuntimeError if not."""
    try:
        import ctranslate2
    except ImportError as exc:
        raise RuntimeError(f"CTranslate2 is not installed. Run: {INSTALL_HINT}") from exc
    try:
        device_count = int(ctranslate2.get_cuda_device_count())
        supported = sorted(ctranslate2.get_supported_compute_types("cuda")) if device_count else []
    except Exception as exc:
        raise RuntimeError(
            "CTranslate2 CUDA initialization failed. Check the CUDA 12 / cuDNN 9 libraries."
        ) from exc
    if device_count < 1:
        raise RuntimeError(
            "CTranslate2 cannot see a CUDA GPU. Check the NVIDIA driver and the CUDA 12 / cuDNN 9 "
            "runtime libraries."
        )
    if compute_type not in supported:
        raise RuntimeError(
            f"Compute type '{compute_type}' is not supported by this GPU runtime. "
            f"Supported types: {', '.join(supported)}."
        )
    return CudaRuntime(device_count, supported)


def _version_of(module_name: str) -> str:
    try:
        module = __import__(module_name)
    except ImportError:
        return "not installed"
    return getattr(module, "__version__", "unknown")


def _detect_cuda() -> tuple[bool, list[str]]:
    try:
        import ctranslate2

        return ctranslate2.get_cuda_device_count() > 0, []
    except Exception as exc:  # pragma: no cover - environment-dependent
        return False, [f"Could not query CUDA devices via CTranslate2: {exc}"]


def _query_gpu(warn_to: list[str] | None) -> tuple[str | None, int | None]:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=10,
        )
        name, vram = result.stdout.strip().splitlines()[0].rsplit(",", 1)
        return name.strip(), int(float(vram))
    except Exception as exc:  # pragma: no cover - environment-dependent
        if warn_to is not None:
            warn_to.append(f"nvidia-smi query failed despite CUDA being detected: {exc}")
        return None, None
