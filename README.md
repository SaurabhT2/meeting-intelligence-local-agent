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
- Optional Ollama at `http://127.0.0.1:11434` for meeting-notes generation
- FFmpeg is **not** required: media duration is read with PyAV (ffprobe is only a fallback)

## Start

1. Extract the complete ZIP to a new folder.
2. Ollama is optional. The launcher leaves the meeting-notes queue disabled by default; see the API compatibility note below before enabling it.
3. In PowerShell, in the extracted folder:

   ```powershell
   Set-ExecutionPolicy -Scope Process Bypass
   .\Start-MeetingWorkspace.ps1 -PreflightOnly
   ```

4. On first run, enter the Supabase server-side key when prompted. It is stored outside the package, under your Windows profile, with restricted permissions. Never put it in the Android app, source control or support messages.
5. `-PreflightOnly` installs dependencies and checks CUDA/Supabase/storage but does **not** claim or process jobs. Review its output first. Running the launcher without `-PreflightOnly` starts the worker and processes eligible jobs from the configured Supabase project; do that only when the queue is controlled and processing is approved.
6. When the worker is running, keep the window open. `Ctrl+C` stops the agent.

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


## Current MI API compatibility notes

- Batch transcription and live-chunk queue contracts are aligned with the current MI API. The local worker propagates transcription `initial_prompt` and honours a live session's `requested_model`.
- The live SQL file is a security-aligned reference copy of the hardened API migration. The Whisper Supabase project already has that migration applied; do not manually re-run the local reference file against production.
- **Meeting-notes queue is disabled by default.** The API supports `template_id`, template-defined sections and human notes. This local agent currently generates the generic notes schema and does not yet implement those template/human-note inputs. Keep `MEETING_NOTES_BASE_URL` blank until that parity is implemented; otherwise the local worker could complete a template job with generic notes.
- The current API database's `claim_live_chunk` function requeues expired leases without checking `attempt_count` against `max_attempts`. This can bypass the retry cap after repeated worker crashes. A follow-up API migration is required; no production migration was applied as part of this review.
- The local agent's segment payload omits optional word-level timestamps supported by the API schema. It remains valid, but word-level transcript navigation is not yet at full parity.
- The private `meeting-audio` bucket currently has a 50 MB object limit. The Android AAC/M4A paths are allowed; the local worker's extra `.mkv` and `.mov` extensions are not in the bucket's current MIME allowlist.

For the Samvad live-transcription exercise, leave meeting notes disabled and validate batch/live transcription first. Monitor GPU memory before enabling any concurrent local LLM workload on an 8 GB RTX 3070.

## Samvad host layout and GitHub Actions runner

The Windows host keeps the local transcription worker and the GitHub Actions runner in separate directories under the same package root. They are independent processes with different responsibilities:

- **Local transcription worker** — `worker/runner.py`, launched by `Start-MeetingWorkspace.ps1`; polls the configured Supabase queues and processes approved transcription work.
- **GitHub Actions runner** — the official GitHub Actions runner application installed under `github-runner/ `; runs repository CI jobs such as Android emulator acceptance. It does not process transcription jobs.

Expected Samvad layout:

```text
Meeting_Workspace_Local_Agent_Windows/
├── worker/                         # Supabase transcription/notes worker code
├── integrations/
├── transcription/
├── models/
├── notes/
├── Start-MeetingWorkspace.ps1      # Starts/preflights the local worker
├── Start-GitHubRunner.ps1          # Starts the GitHub Actions runner
└── github-runner/                  # Local runner installation; not committed
    ├── config.cmd
    ├── run.cmd
    ├── bin/
    ├── externals/
    └── _work/
```

### GitHub Actions runner setup

The runner is registered at repository scope to `https://github.com/SaurabhT2/meeting-intelligence-android` with:

- Runner group: `Default`
- Runner name: `Samvad`
- Labels: `self-hosted`, `Windows`, `X64`
- Work folder: `_work`
- Installation directory: `github-runner/` under this package root

To start the already-configured runner interactively, open PowerShell in this package root and run:

```powershell
.\\Start-GitHubRunner.ps1
```

Keep that terminal open while GitHub Actions jobs are running. Press `Ctrl+C` to stop the runner. The current setup is interactive, not a Windows service. Do not run a second copy while one is already listening.

For initial registration or re-registration, use the repository's **Settings → Actions → Runners → New self-hosted runner** page and follow its current Windows x64 instructions. Select the `Default` runner group, use the name and labels above, and accept `_work`. Registration tokens are temporary: enter them only in the local terminal and never commit or share them.

The `github-runner/` directory is intentionally excluded from Git. It contains downloaded executable files, runner credentials and transient job workspaces; only the setup instructions and launcher belong in this repository. Do not copy `.runner`, `.credentials*`, or other registration files into source control.

**Security:** GitHub warns against using self-hosted runners for public repositories because untrusted pull-request workflows can execute code on the host. Keep workflows that target this runner restricted to trusted changes and do not run fork pull-request code on Samvad. Review repository Actions permissions and workflow triggers before enabling additional jobs.

The local transcription worker and GitHub Actions runner must be started and stopped independently. Starting one does not start, claim jobs for, or stop the other.
