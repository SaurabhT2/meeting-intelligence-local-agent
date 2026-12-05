"""Standalone local transcription CLI (the same engine the queue worker uses).

    python -m transcription.cli interview.mp4 --model large-v3 --language hi --output out/
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from transcription.audio_utils import (
    MediaProbeError,
    UnsupportedFileError,
    get_file_size_bytes,
    probe_duration_seconds,
    validate_input_file,
)
from transcription.console import format_fatal_diagnostic, print_banner, print_environment_summary
from transcription.device_utils import DeviceInfo, cpu_fallback, resolve_device
from transcription.environment_check import get_backend_versions, run_environment_check
from transcription.formatting import format_bytes, format_duration
from transcription.logging_utils import setup_logging
from transcription.output_writer import write_metadata, write_transcript
from transcription.transcription_engine import (
    LANGUAGE_NAMES,
    WHISPER_MODELS,
    Segment,
    TranscriptionEngine,
)

BACKEND_NAME = "faster-whisper"
PROGRESS_INTERVAL_SECONDS = 15.0
EXIT_SUCCESS, EXIT_FAILURE, EXIT_INTERRUPTED = 0, 1, 130
STATUS_EXIT_CODES = {"success": EXIT_SUCCESS, "interrupted": EXIT_INTERRUPTED, "failed": EXIT_FAILURE}


@dataclass
class TranscriptionRun:
    """Mutable outcome of a transcription pass; keeps partial segments if interrupted."""

    segments: list[Segment] = field(default_factory=list)
    language: str = "unknown"
    language_confidence: float = 0.0
    status: str = "success"
    started_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    ended_at: datetime = field(default_factory=lambda: datetime.now(UTC))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m transcription.cli",
        description="Local offline transcription (faster-whisper) for NVIDIA GPUs or CPU.",
    )
    parser.add_argument("input_file", type=Path, help="Media file (mp3, wav, m4a, mp4, mkv, mov).")
    parser.add_argument("--model", default="large-v3", choices=sorted(WHISPER_MODELS),
                        help="Whisper model (default: large-v3).")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"],
                        help="Compute device; 'auto' uses CUDA and falls back to CPU if it fails.")
    parser.add_argument("--language", default=None,
                        help="Force a language code (e.g. 'en', 'hi'); omit to auto-detect.")
    parser.add_argument("--output", default=Path("output"), type=Path,
                        help="Output directory (default: output/).")
    parser.add_argument("--beam-size", default=5, type=int,
                        help="Beam width; higher is more accurate but slower (default: 5).")
    parser.add_argument("--vad", default=True, action=argparse.BooleanOptionalAction,
                        help="Voice-activity filtering (default: enabled).")
    parser.add_argument("--compute-type", default=None,
                        help="CTranslate2 compute type (float16, int8_float16, int8, ...).")
    parser.add_argument("--verbose", action="store_true", help="DEBUG-level console logging.")
    return parser.parse_args(argv)


def load_engine(
    model: str, device_info: DeviceInfo, requested_device: str, logger: logging.Logger
) -> tuple[TranscriptionEngine, DeviceInfo]:
    """Load the engine; with device 'auto', a failed CUDA load falls back to CPU."""
    try:
        return TranscriptionEngine(model, device_info), device_info
    except RuntimeError as exc:
        if device_info.device != "cuda" or requested_device == "cuda":
            raise
        logger.warning("GPU model initialization failed: %s", exc)
        print("GPU initialization failed — falling back to CPU automatically.")
        fallback = cpu_fallback()
        return TranscriptionEngine(model, fallback), fallback


def transcribe_with_progress(
    engine: TranscriptionEngine,
    args: argparse.Namespace,
    duration_seconds: float,
    logger: logging.Logger,
) -> TranscriptionRun:
    run = TranscriptionRun()
    started = last_report = time.monotonic()
    try:
        stream, info = engine.transcribe_stream(
            audio_path=args.input_file,
            language=args.language,
            beam_size=args.beam_size,
            use_vad=args.vad,
        )
        for segment in stream:
            run.segments.append(segment)
            now = time.monotonic()
            if now - last_report >= PROGRESS_INTERVAL_SECONDS:
                _print_progress(segment, len(run.segments), duration_seconds, now - started)
                last_report = now
        run.language = info.detected_language
        run.language_confidence = info.language_confidence
        logger.info(
            "Detected language: %s (%s) confidence=%.1f%%",
            run.language, LANGUAGE_NAMES.get(run.language, "unknown"), run.language_confidence * 100,
        )
    except KeyboardInterrupt:
        run.status = "interrupted"
        logger.warning("Interrupted after %d segments — preserving partial transcript.", len(run.segments))
        print(f"\n\nInterrupted — preserving {len(run.segments)} segments already transcribed.")
    except RuntimeError as exc:
        run.status = "failed"
        logger.error(str(exc))
        print(f"\nError during transcription: {exc}")
    run.ended_at = datetime.now(UTC)
    return run


def _print_progress(segment: Segment, count: int, duration: float, elapsed: float) -> None:
    if duration:
        pct = min(100.0, segment.end / duration * 100)
        print(f"  ... {pct:5.1f}% ({format_duration(segment.end)} / {format_duration(duration)})"
              f" | elapsed {elapsed:.0f}s")
    else:
        print(f"  ... {count} segments processed | elapsed {elapsed:.0f}s")


def build_metadata(
    args: argparse.Namespace,
    run: TranscriptionRun,
    device_info: DeviceInfo,
    file_size_bytes: int,
    duration_seconds: float,
    elapsed_seconds: float,
) -> dict:
    fw_version, ct2_version = get_backend_versions()
    return {
        "status": run.status,
        "input_filename": args.input_file.name,
        "input_path": str(args.input_file.resolve()),
        "file_size_bytes": file_size_bytes,
        "file_size_human": format_bytes(file_size_bytes),
        "duration_seconds": round(duration_seconds, 2),
        "duration_formatted": format_duration(duration_seconds),
        "detected_language": run.language,
        "detected_language_name": LANGUAGE_NAMES.get(run.language, run.language),
        "language_confidence": round(run.language_confidence, 4),
        "forced_language": args.language,
        "model": args.model,
        "backend": BACKEND_NAME,
        "backend_version": fw_version,
        "ctranslate2_version": ct2_version,
        "device": device_info.device,
        "device_auto_fallback_from_cuda": device_info.was_auto_fallback,
        "gpu_used": device_info.gpu_name,
        "vram_mb": device_info.vram_mb,
        "compute_type": device_info.compute_type,
        "beam_size": args.beam_size,
        "vad_enabled": args.vad,
        "segment_count": len(run.segments),
        "transcription_start_utc": run.started_at.isoformat(),
        "transcription_end_utc": run.ended_at.isoformat(),
        "execution_time_seconds": round(elapsed_seconds, 2),
    }


def print_summary(run: TranscriptionRun, elapsed: float, transcript: Path, metadata: Path) -> None:
    label = run.status.upper() if run.status != "failed" else "FAILURE"
    print_banner(f"Transcription {label}")
    print(f"Status            : {label}")
    if run.status != "failed":
        name = LANGUAGE_NAMES.get(run.language, run.language)
        print(f"Detected language : {run.language} ({name}) [{run.language_confidence * 100:.1f}% confidence]")
    print(f"Segments          : {len(run.segments)}")
    print(f"Elapsed time      : {elapsed:.1f}s")
    print(f"Transcript        : {transcript}")
    print(f"Metadata          : {metadata}")
    print()


def run(args: argparse.Namespace) -> int:
    logger = setup_logging(args.verbose)
    started = time.monotonic()
    logger.debug("Startup args: %s", vars(args))

    try:
        validate_input_file(args.input_file)
    except (FileNotFoundError, UnsupportedFileError) as exc:
        logger.error(str(exc))
        return EXIT_FAILURE

    report = run_environment_check(args.device)
    for warning in report.warnings:
        logger.warning(warning)
    if report.is_fatal:
        diagnostic = format_fatal_diagnostic(report)
        logger.error(diagnostic)
        print(f"\n{diagnostic}\n")
        return EXIT_FAILURE

    device_info = resolve_device(args.device, args.compute_type, report)
    print_environment_summary(report, args.model, device_info.device)

    try:
        duration_seconds = probe_duration_seconds(args.input_file)
    except MediaProbeError as exc:
        logger.warning("%s (continuing without duration metadata)", exc)
        duration_seconds = 0.0
    file_size_bytes = get_file_size_bytes(args.input_file)
    print(f"Input file   : {args.input_file.name} ({format_bytes(file_size_bytes)})")
    print(f"Duration     : {format_duration(duration_seconds) if duration_seconds else 'unknown'}")
    print(f"VAD filter   : {'enabled' if args.vad else 'disabled'}")
    print(f"Beam size    : {args.beam_size}")
    print("-" * 50)

    print("\nLoading model...")
    try:
        engine, device_info = load_engine(args.model, device_info, args.device, logger)
    except RuntimeError as exc:
        logger.error(str(exc))
        print(
            f"\nModel loading failed: {exc}\n"
            "  Fixes:\n"
            "    - Try a smaller --model (e.g. medium) if this is a VRAM error.\n"
            "    - Try --device cpu to rule out a GPU/driver issue.\n"
            "    - Re-run with --verbose for full detail (also in logs/transcribe.log)."
        )
        return EXIT_FAILURE
    if device_info.was_auto_fallback:
        print("Device (final): CPU (auto fallback from CUDA)")

    print("\nTranscription started...")
    result = transcribe_with_progress(engine, args, duration_seconds, logger)
    elapsed = time.monotonic() - started

    # Always write outputs, even after an interrupt or failure, to keep partial work.
    try:
        stem = args.input_file.stem
        transcript_path = write_transcript(result.segments, args.output, stem)
        metadata = build_metadata(args, result, device_info, file_size_bytes, duration_seconds, elapsed)
        metadata_path = write_metadata(metadata, args.output, stem)
    except RuntimeError as exc:
        logger.error(str(exc))
        print(f"\nError writing output files: {exc}")
        return EXIT_FAILURE

    print_summary(result, elapsed, transcript_path, metadata_path)
    print("Log file          : logs/transcribe.log\n")
    return STATUS_EXIT_CODES[result.status]


def main() -> None:
    args = parse_args()
    try:
        exit_code = run(args)
    except KeyboardInterrupt:
        print("\nInterrupted by user before transcription began. Nothing to save.")
        exit_code = EXIT_INTERRUPTED
    except Exception as exc:  # top-level safety net
        setup_logging(args.verbose).error("Unexpected error: %s", exc, exc_info=True)
        print_banner("Transcription FAILURE")
        print(f"Status : FAILURE\nReason : {exc}\nSee logs/transcribe.log for full detail.")
        exit_code = EXIT_FAILURE
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
