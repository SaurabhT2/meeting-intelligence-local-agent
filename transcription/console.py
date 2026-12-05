"""Console presentation for the standalone CLI."""

from __future__ import annotations

from transcription.environment_check import EnvironmentReport


def print_banner(text: str) -> None:
    print(f"\n{'=' * 50}\n{text}\n{'=' * 50}")


def print_environment_summary(report: EnvironmentReport, model: str, device_used: str) -> None:
    print("=" * 50)
    print("Meeting Workspace Transcriber")
    print("=" * 50)
    print("Backend       : Faster-Whisper")
    print(f"Model         : {model}")
    print(f"Device        : {device_used.upper()}")
    if device_used == "cuda":
        print(f"GPU           : {report.gpu_name or 'Unknown NVIDIA GPU'}")
        if report.vram_mb:
            print(f"VRAM          : {report.vram_mb} MB")
    else:
        print(f"CUDA          : {'Detected (not used)' if report.cuda_detected else 'Not detected'}")
    print(f"Python        : {report.python_version}")
    print(f"faster-whisper: {report.faster_whisper_version or 'unknown'}")
    print(f"CTranslate2   : {report.ctranslate2_version or 'unknown'}")
    print("-" * 50)


def format_fatal_diagnostic(report: EnvironmentReport) -> str:
    lines = ["Environment validation failed — cannot proceed:", ""]
    lines.extend(f"  - {error}" for error in report.fatal_errors)
    return "\n".join(lines)
