# Meeting Workspace — Windows Local Agent

Windows-native local inference runtime for Meeting Intelligence. It executes machine-dependent inference only: Faster-Whisper transcription and Ollama chat/embedding inference on the local PC, with optional pyannote speaker diarization.

**The API owns application orchestration and data.** The Local Agent has no Supabase URL, service-role key, PostgREST access, or direct Storage credentials. It authenticates to the API broker, claims eligible inference work, runs the requested local model, and returns the result. Prompts, workflow steps, retries, validation, persistence and client-facing state remain API-owned.

```text
Android / iOS / Web
        |
        v
   Vercel API  <----> Supabase
        |          (workflow state, queue, leases, retries, storage, persistence)
        |
        | authenticated Local Agent broker
        v
Windows Local Agent
        |
        +--> Faster-Whisper / CUDA GPU
        +--> Ollama (Qwen chat + Nomic embeddings)
        +--> optional pyannote diarization
```

## Responsibility boundary

| Component | Owns |
|---|---|
| API + Supabase | Authentication, prompts, meeting-intelligence workflow, job creation and eligibility, queue state, leases, retries, validation, persistence, notifications and audit/state transitions |
| Local Agent | Polling the API broker, running Whisper/Ollama model requests, optional local diarization, renewing execution leases and returning inference results |
| Local Agent must not | Hold Supabase credentials, query tables/RPCs directly, choose workflow steps or retry policy, construct application prompts, persist meeting records, or own client-facing state |

The agent has a small polling loop and lease-heartbeat client because long-running inference must periodically prove that its API lease is alive. This is execution plumbing, not application orchestration. The API remains authoritative for job eligibility, state transitions and persistence.

## Inference queues

The Local Agent supports three API-brokered execution queues:
- **Live transcription:** opt-in, latency-sensitive streaming chunks.
- **Batch transcription:** Faster-Whisper jobs.
- **Ollama inference:** API-authored chat-completion and embedding requests. The agent executes the supplied request without creating prompts or changing workflow state.

The local polling loop uses bounded fairness so lower-priority work is not starved. API queue eligibility and lease ownership remain authoritative; there is no separate API-side Ollama worker to install or run.

## Runtime

- Windows-native Python (3.13 recommended; 3.11+ supported).
- Faster-Whisper `1.2.1`, CTranslate2 `4.8.1`, CUDA 12 cuBLAS/cuDNN packages in an isolated virtual environment.
- NVIDIA GPU visible to CTranslate2.
- Ollama for local chat and embedding inference.
- Optional pyannote speaker diarization (local CPU/GPU).
- FFmpeg is not required; media duration is read with PyAV (ffprobe is only a fallback).

## Start

1. Keep the Ollama Windows app running and confirm these models are installed:
   ```powershell
   ollama pull qwen2.5:7b
   ollama pull nomic-embed-text
   ```
   If they are already installed, no download is needed.
2. Extract the complete Local Agent package to a folder. Do not use the legacy API-repository worker ZIP; use this repository's Windows Local Agent package.
3. In PowerShell, from the extracted repository/package root:
   ```powershell
   Set-ExecutionPolicy -Scope Process Bypass
   .\Start-MeetingWorkspace.ps1 -PreflightOnly
   ```
4. On first run, enter the production API URL and the dedicated `LOCAL_AGENT_TOKEN` configured on the API. The launcher stores it outside the package under your Windows profile with restricted file permissions. **Do not enter a Supabase key.**
5. Preflight checks CUDA, both Ollama models and authenticated API-broker reachability. It does not claim or process jobs.
6. Once preflight passes, start the agent:
   ```powershell
   .\Start-MeetingWorkspace.ps1
   ```
   Keep the window open. Press `Ctrl+C` to stop the agent.

The launcher creates the venv at `%LOCALAPPDATA%\MeetingWorkspace\venv`, keeps configuration in `%APPDATA%\MeetingWorkspace\worker.env`, and writes logs to `%LOCALAPPDATA%\MeetingWorkspace\logs`. It removes legacy Supabase service-role credentials and obsolete API-side Ollama settings from the local environment file.

## Configuration

- `API_BASE_URL`: deployed HTTPS API base URL.
- `LOCAL_AGENT_TOKEN`: dedicated API broker secret; never a Supabase key.
- `WHISPER_MODEL_SIZE`, `WHISPER_DEVICE`, `WHISPER_COMPUTE_TYPE`: Faster-Whisper local inference settings.
- `MEETING_NOTES_BASE_URL`: local Ollama OpenAI-compatible base URL (default `http://127.0.0.1:11434/v1`).
- `MEETING_NOTES_MODEL`: local chat model (default `qwen2.5:7b`).
- `MEETING_EMBEDDING_MODEL`: local embedding model (default `nomic-embed-text`).
- `WORKER_POLL_INTERVAL_SECONDS`, `WORKER_LEASE_SECONDS`, `WORKER_HEARTBEAT_SECONDS`: execution polling and lease heartbeat settings.
- `LIVE_TRANSCRIPTION_ENABLED`: opt-in local live-chunk inference.
- `DIARIZATION_ENABLED`: opt-in local speaker diarization.

### Optional modes

Speaker labels are off by default. To enable them, run `Start-MeetingWorkspace.ps1 -EnableDiarization`. The first run asks for a Hugging Face token. Accept the conditions on both `pyannote/speaker-diarization-3.1` and `pyannote/segmentation-3.0`; the token stays in the private local environment file and is never sent to the API.

Live transcription is also off by default. Run `Start-MeetingWorkspace.ps1 -EnableLiveTranscription` to enable it. The API remains responsible for session/chunk ownership, ordering, leases, retries and persistence.

## Logs

- `worker.log`: broker polling, lease lifecycle, queue activity and errors.
- `transcribe.log`: Faster-Whisper engine detail.

## Development

```powershell
pip install -e ".[dev]"
pytest
ruff check .
```

Automated tests use `httpx.MockTransport`; they do not require a GPU, Supabase credentials, model downloads or a deployed API.