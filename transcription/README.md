# Transcription package

Pure speech-to-text. It has no knowledge of queues, Supabase or the worker, so it can be used (and tested) on its own.

- `transcription_engine.py` — Faster-Whisper model loading and lazy segment streaming; the supported model list
- `environment_check.py` — Python/backend/CUDA diagnostics, backend versions, CUDA runtime verification
- `device_utils.py` — CUDA/CPU and compute-type selection
- `audio_utils.py` — media validation and duration/size inspection (PyAV, ffprobe fallback)
- `formatting.py` — byte, duration and timestamp formatting
- `output_writer.py` — local TXT/JSON output for the CLI
- `logging_utils.py` — the `transcribe` logger (console optional, `transcribe.log`)
- `console.py` — CLI banners and summaries
- `cli.py` — `python -m transcription.cli`

The queue worker adapts this engine in `worker/transcription_processor.py`; the CLI uses it directly.
