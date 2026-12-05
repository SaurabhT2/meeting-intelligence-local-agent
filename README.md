# Meeting Workspace — Windows Local Agent

Windows-native background agent for Meeting Workspace. It runs local Faster-Whisper transcription on the NVIDIA GPU and optional meeting-notes generation through a local OpenAI-compatible model server (Ollama). The deployed API stays on Vercel; Supabase stays the queue, private audio store and persistence layer.

```text
Android / Web
    |
    v
Vercel API  <---->  Supabase (jobs, private audio, transcripts, notes)
                         ^
                         |
              Windows Local Agent (this package)
                 |                  |
                 v                  v
       Faster-Whisper (GPU)    Ollama / Qwen
```

## Layout and responsibilities

Each package has one job. Dependencies point **downwards only**:

```text
worker  ──►  integrations, transcription, diarization, notes  ──►  models
```

| Package | Responsibility | May depend on |
|---|---|---|
| `models/` | Pure data contracts: claimed jobs, results, meeting notes, diarization, shared exceptions. No I/O. | nothing |
| `transcription/` | Speech-to-text engine, device/environment checks, media inspection, standalone CLI. Knows nothing about queues or Supabase. | nothing |
| `diarization/` | Optional speaker labelling (pyannote). | `models` |
| `notes/` | Meeting-notes domain: prompts, chunking, merging, generation, domain errors. Talks to any `ChatClient`. | `models` |
| `integrations/` | Adapters to external systems only: Supabase (queues, storage, meetings) and the LLM HTTP API. No business rules. | `models`, `notes.errors` |
| `worker/` | Orchestration: the generic lease/heartbeat/complete/fail cycle, the two processors, polling loop, config, logging, preflight, composition root. | everything above |

Inside `worker/`:

- `ports.py` — the interfaces the worker depends on (`JobQueue`, `JobProcessor`, `AudioStore`, `Diarizer`, `MeetingReader`, `NotesGenerator`). Adapters satisfy them structurally, so the worker is tested with plain fakes.
- `queue_worker.py` — **one** generic `QueueWorker` used for both queues (claim → process under heartbeat → complete/fail). It knows nothing about what a job does.
- `lease.py` — `LeaseHeartbeat`, the background lease renewal.
- `transcription_processor.py` / `notes_processor.py` — turn one claimed job into a result and map failures to stable error codes.
- `loop.py` — fair rotation across queues, per-queue failure isolation, idle backoff.
- `bootstrap.py` — the only module that wires concrete adapters together.
- `config.py`, `logging_setup.py`, `preflight.py`, `runner.py` — settings, logging, pre-start checks, process entry point.

There is intentionally no local API server, router or JWT verifier; those stay in the Vercel API. The agent uses its server-side Supabase credential only to claim and process background jobs.

## Runtime

- Windows native Python (3.13 recommended; 3.11+ supported)
- Faster-Whisper `1.2.1`, CTranslate2 `4.8.1`, CUDA 12 cuBLAS/cuDNN packages in the isolated venv
- NVIDIA GPU visible to CTranslate2
- Ollama at `http://127.0.0.1:11434` with `qwen2.5:7b` for meeting notes
- FFmpeg is **not** required: media duration is read with PyAV (ffprobe is only a fallback)

## Start

1. Extract the complete ZIP to a new folder.
2. Make sure the Windows Ollama app is running and `qwen2.5:7b` is installed.
3. In PowerShell, in the extracted folder:

   ```powershell
   Set-ExecutionPolicy -Scope Process Bypass
   .\Start-MeetingWorkspace.ps1
   ```

4. On first run, enter the Supabase server-side key when prompted. It is stored outside the package, under your Windows profile, with restricted permissions. Never put it in the Android app, source control or support messages.
5. Keep the window open. `Ctrl+C` stops the agent.

The launcher creates the venv at `%LOCALAPPDATA%\MeetingWorkspace\venv`, keeps configuration in `%APPDATA%\MeetingWorkspace\worker.env`, and writes logs to `%LOCALAPPDATA%\MeetingWorkspace\logs`. It runs `pip` only when `pyproject.toml` changed; use `.\Start-MeetingWorkspace.ps1 -Reinstall` to force it.

## Logs

- `worker.log` — lifecycle, queue activity, errors and full tracebacks (rotating, 5 MB × 3). Primary log for queued jobs.
- `transcribe.log` — Faster-Whisper engine detail.

## Standalone transcription CLI

```powershell
& "$env:LOCALAPPDATA\MeetingWorkspace\venv\Scripts\python.exe" -m transcription.cli --help
```

Standalone output is local; queued jobs are persisted through Supabase. Both use the same `TranscriptionEngine`.

## Development

```powershell
pip install -e ".[dev]"
pytest
ruff check .
```

The test suite needs no GPU, model or network: Supabase is exercised through `httpx.MockTransport` and the LLM through a fake client.

## Speaker labels (diarization)

Off by default. To turn it on:

```powershell
.\Start-MeetingWorkspace.ps1 -EnableDiarization
```

The first time it asks for a Hugging Face token. Before that, while signed in to Hugging Face:

1. Accept the conditions on <https://huggingface.co/pyannote/speaker-diarization-3.1> **and**
   <https://huggingface.co/pyannote/segmentation-3.0>.
2. Create a read-only token at <https://huggingface.co/settings/tokens>.

The launcher stores the token in `worker.env`, installs `pyannote.audio` 4.x, and the preflight confirms that the
token can reach both models before the worker starts. Turn it off with `-DisableDiarization`.

**GPU speed.** The default Windows PyTorch wheel is CPU-only. If the launcher warns that PyTorch cannot see your GPU,
install a CUDA build once (match the CUDA version to your driver at <https://pytorch.org>):

```powershell
& "$env:LOCALAPPDATA\MeetingWorkspace\venv\Scripts\python.exe" -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
```

`DIARIZATION_DEVICE` can be `auto` (default), `cuda` or `cpu`. If diarization fails for any reason, the transcript is
still delivered, just without speaker labels; check the log in `%LOCALAPPDATA%\MeetingWorkspace\logs`.

## Live transcription

Off by default. One-time setup:

1. Confirm that the canonical API migration `20261127143152_hardened_live_transcription.sql` is applied to the target Supabase environment. The local `sql/001_live_transcription.sql` is a security-aligned reference copy for tests; do not reapply it to the already-migrated Whisper production project.
   (It assumes the audio bucket is named `meeting-audio`; edit the storage policy if yours differs.)
2. Run `.\Start-MeetingWorkspace.ps1 -EnableLiveTranscription`. The preflight confirms the database objects exist.
3. In the mobile app, switch on **Live transcript (beta)** before recording.

The phone streams 30-second chunks; the agent transcribes them in order, sharing the already-loaded Whisper model, and
the phone shows the text as it arrives. When the recording stops, the full file is transcribed as before (with speaker
labels if enabled) and replaces the live text. Turn it off with `-DisableLiveTranscription`.

## Boundaries

- This package does not deploy or modify the Vercel API.
- It does not change Supabase schema, RPCs (names and parameters are unchanged), bucket policies or auth.
- Diarization stays disabled by default (see above to enable it).
- The launcher preserves the existing external `worker.env`.

See [CHANGES.md](CHANGES.md) for what changed in 1.2.0 and which behaviours differ.
