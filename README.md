# Meeting Workspace — Windows Local Agent

Windows-native local inference runtime for Meeting Intelligence. It performs machine-dependent work only: Faster-Whisper transcription on the local NVIDIA GPU and optional pyannote speaker diarization.

**The API owns orchestration and data.** The Local Agent has no Supabase URL, service-role key, PostgREST access, or direct Storage credentials. It authenticates to the API broker, receives a task with a short-lived signed audio URL, runs local inference, and returns the result. The API validates the lease, applies retry policy, persists transcripts and live chunks, and issues future tasks.

```text
Android / iOS / Web
        |
        v
   Vercel API  <----> Supabase
        |          (queue, leases, retries, storage, transcripts)
        |
        | authenticated Local Agent broker
        v
Windows Local Agent
        |
        +--> Faster-Whisper / CUDA GPU
        +--> optional pyannote diarization
```

## Responsibility boundary

| Component | Owns |
|---|---|
| API + Supabase | Authentication, job creation, queue selection, leases, retries, cancellation, signed URLs, persistence, notifications and audit/state transitions |
| Local Agent | Downloading task audio through an expiring URL, local model loading, transcription, optional local diarization, and returning results |
| Local Agent must not | Hold Supabase service-role credentials, query tables/RPCs directly, choose retry state, persist transcript rows, or orchestrate notes/assistant workflows |

The Local Agent still has a small execution loop and lease-heartbeat client because long-running GPU inference must periodically prove that the API lease is alive. The lease itself and every state transition remain API-owned.

## Queue priority and fairness

The API and Local Agent run separate queue schedulers because they own different work:

- **API local-model scheduler:** assistant Q&A/interactive analysis is checked before meeting-notes generation. The scheduler serializes local Ollama work; notes are claimed when the assistant queue has no eligible job.
- **Windows Local Agent scheduler:** live transcription is the first-priority queue when enabled; batch transcription is lower priority. To prevent indefinite batch starvation, the loop allows a lower-priority queue to claim after at most three consecutive priority jobs (configurable in the `AgentLoop` constructor). If live transcription is disabled, batch transcription is the only queue.
- These schedulers do not form a single cross-process global queue. API-owned Ollama work and Local Agent ASR work are separate execution pools. Do not describe them as one strict global ordering.

## Runtime

- Windows native Python (3.13 recommended; 3.11+ supported)
- Faster-Whisper `1.2.1`, CTranslate2 `4.8.1`, CUDA 12 cuBLAS/cuDNN packages in the isolated venv
- NVIDIA GPU visible to CTranslate2
- Optional pyannote speaker diarization (local CPU/GPU)
- FFmpeg is not required: media duration is read with PyAV (ffprobe is only a fallback)

## Start

1. Extract the complete ZIP to a new folder.
2. Configure `LOCAL_AGENT_TOKEN` in the API environment with a high-entropy secret of at least 32 characters. Set `FEATURE_SHARED_GPU_TRANSCRIPTION_ENABLED=true`; set `FEATURE_LIVE_TRANSCRIPTION_ENABLED=true` only if live chunks should be processed. Do not use a Supabase key.
3. In PowerShell, in the extracted folder:

   ```powershell
   Set-ExecutionPolicy -Scope Process Bypass
   .\Start-MeetingWorkspace.ps1 -PreflightOnly
   ```

4. On first run, enter the HTTPS API base URL and the same Local Agent token configured on the API. The token is stored outside the package under your Windows profile, with restricted file permissions.
5. `-PreflightOnly` installs dependencies and checks CUDA, optional diarization access and authenticated API broker reachability. It does not claim or process jobs.
6. Once preflight passes, run `Start-MeetingWorkspace.ps1` to process eligible transcription jobs. Keep the window open; `Ctrl+C` stops the agent.

The launcher creates the venv at `%LOCALAPPDATA%\MeetingWorkspace\venv`, keeps configuration in `%APPDATA%\MeetingWorkspace\worker.env`, and writes logs to `%LOCALAPPDATA%\MeetingWorkspace\logs`. It removes legacy Supabase service-role credentials from the local environment file when migrating an existing installation.

## Configuration

- `API_BASE_URL`: deployed HTTPS API base URL.
- `LOCAL_AGENT_TOKEN`: dedicated API broker secret; never a Supabase key.
- `WORKER_POLL_INTERVAL_SECONDS`: local polling interval.
- `WORKER_LEASE_SECONDS` / `WORKER_HEARTBEAT_SECONDS`: lease duration and renewal interval. The API validates and enforces ownership.
- `WHISPER_PROVIDER`: `faster-whisper` (default) or `whisper.cpp`.
- `WHISPER_MODEL_SIZE`, `WHISPER_DEVICE`, `WHISPER_COMPUTE_TYPE`: Faster-Whisper local inference settings.
- `WHISPER_CPP_BINARY`, `WHISPER_CPP_MODEL_PATH`, `WHISPER_CPP_THREADS`, `WHISPER_CPP_TIMEOUT_SECONDS`: optional local whisper.cpp CLI configuration. The model path must point to an installed local GGML model. Live transcription currently requires Faster-Whisper; configuration fails fast if whisper.cpp and live transcription are both enabled.
- When `WHISPER_PROVIDER=whisper.cpp`, the Windows launcher installs the CPU runtime only (plus optional diarization), skips CUDA checks, and verifies the local binary/model before the worker starts. PyAV is part of the base runtime for media-duration probing.

### Using the whisper.cpp provider

1. Install a local `whisper-cli` binary and download a compatible GGML model separately; the agent does not download executables or model weights.
2. Edit the private `%APPDATA%\\MeetingWorkspace\\worker.env` file:
   ```ini
   WHISPER_PROVIDER=whisper.cpp
   WHISPER_CPP_BINARY=whisper-cli
   WHISPER_CPP_MODEL_PATH=C:\\Models\\ggml-medium.bin
   WHISPER_CPP_THREADS=4
   WHISPER_CPP_TIMEOUT_SECONDS=1800
   LIVE_TRANSCRIPTION_ENABLED=false
   GPU_MIN_FREE_MIB=0
   ```
3. Run `Start-MeetingWorkspace.ps1 -PreflightOnly`. It verifies the executable, model file and authenticated API broker without requiring CUDA.
4. After preflight passes, start the agent normally. Use the default Faster-Whisper provider to restore the existing GPU path.

The first whisper.cpp batch job should be checked against a representative reference recording before production use. Record audio duration, wall-clock transcription time, real-time factor (wall-clock seconds / audio seconds), language correctness and transcript quality. The automated CI suite mocks the CLI; it does not claim real model performance.
- `LIVE_TRANSCRIPTION_ENABLED`: opt-in local live-chunk inference.
- `DIARIZATION_ENABLED`: opt-in local speaker diarization.

## Logs

- `worker.log`: broker polling, lease lifecycle, queue activity and errors.
- `transcribe.log`: Faster-Whisper engine detail.

## Standalone transcription CLI

```powershell
& "$env:LOCALAPPDATA\MeetingWorkspace\venv\Scripts\python.exe" -m transcription.cli --help
```

Standalone output remains local and does not submit a server job.

## Development

```powershell
pip install -e ".[dev]"
pytest
ruff check .
```

The automated tests use `httpx.MockTransport`; they do not require a GPU, Supabase credentials, model downloads or a deployed API.

## Speaker labels (diarization)

Off by default. To enable:

```powershell
.\Start-MeetingWorkspace.ps1 -EnableDiarization
```

The first time it asks for a Hugging Face token. Accept the conditions on both `pyannote/speaker-diarization-3.1` and `pyannote/segmentation-3.0`, then create a read-only token at <https://huggingface.co/settings/tokens>. The token is stored in the private `worker.env`; it is never sent to the API.

If PyTorch cannot see the GPU, install a CUDA build matching the driver from <https://pytorch.org>. If diarization fails, transcription can still complete without speaker labels.

## Live transcription

Off by default. Run `Start-MeetingWorkspace.ps1 -EnableLiveTranscription` to enable local processing of live chunks. The API remains responsible for session/chunk ownership, ordering, leases, retries and persistence. The agent receives only the next eligible chunk and its previous successful text as prompt context.
