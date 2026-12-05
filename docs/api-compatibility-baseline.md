# Meeting Workspace Local Agent — MI API Integration Baseline

**Reviewed:** 2026-12-05  
**Local-agent repository:** `SaurabhT2/meeting-intelligence-local-agent`  
**Target:** current `main` branches of the MI API and Android repositories, plus the connected Whisper Supabase project.

## 1. Batch transcription queue

| Contract | Current API | Local agent | Result |
|---|---|---|---|
| Claim | `claim_transcription_job(p_worker_id, p_lease_seconds)` | Same RPC and arguments | Aligned |
| Complete | `complete_transcription_job` with job/worker/provider/result/segments/speakers/diarization fields | Same RPC and parameter names | Aligned |
| Renew | Conditional PostgREST PATCH of the owned, unexpired processing row | Same ownership/status/lease filters | Aligned |
| Fail | Conditional PATCH; retries until `max_attempts` | Same state transitions and ownership filters | Aligned |
| Context | `initial_prompt` is returned with the claimed job | Now mapped into the job model and passed to Faster-Whisper | Fixed in local-agent main |

The API's upload endpoint stores normal audio under an owner-scoped path of the form `{owner_id}/{object_name}`. The local worker downloads the claimed `audio_object_path` from the private bucket and does not construct a replacement path.

## 2. Live transcription

| Contract | Current API / database | Local agent | Result |
|---|---|---|---|
| Claim | `claim_live_chunk(p_worker_id, p_lease_seconds)` | Same RPC and arguments | Aligned |
| Renew | `renew_live_chunk_lease(p_session_id, p_chunk_index, p_worker_id, p_lease_seconds)` | Same RPC and arguments | Aligned |
| Complete | `complete_live_chunk` with text, segments, language and confidence | Same RPC and parameter names | Aligned |
| Fail | `fail_live_chunk` with error/retry parameters | Same RPC and parameter names | Aligned |
| Ordering | A chunk waits for its predecessor to succeed or fail; successful predecessor text is returned as context | Previous text is passed to Whisper as the next chunk's prompt | Aligned |
| Model | Claim response includes session `requested_model` | Now mapped and passed to the shared model cache | Fixed in local-agent main |

Android stores AAC chunks in order and uploads them under `live/{owner_id}/{session_id}/{chunk_index}.aac`. The database insert policy validates that exact path against the authenticated owner, session and chunk index.

### Open API/database reliability defect

The currently applied `claim_live_chunk` function first changes every expired `processing` chunk back to `queued`, without checking `attempt_count >= max_attempts`. A worker that repeatedly crashes while holding a chunk can therefore bypass the intended retry cap. This is present in the connected database function and the current API migration source.

**Required follow-up:** add an API migration that marks expired chunks at their attempt limit as terminally failed, requeues only expired chunks still below the limit, and adds a regression test. This review did not apply a database migration.

## 3. Storage and access control

Live checks against the connected Supabase project confirmed:

- Bucket: `meeting-audio`
- Visibility: private
- Maximum object size: 52,428,800 bytes (50 MiB)
- Allowed MIME types include `audio/aac`, `audio/mp4`, `audio/m4a`, `audio/x-m4a`, `audio/mpeg`, `audio/wav` and `video/mp4`
- Authenticated storage INSERT policy confines live uploads to `live/{auth.uid()}/...`
- `live_sessions` and `live_chunks` have owner-scoped select/insert policies; session close is constrained to a recording-to-closed transition
- The worker uses the server-side service-role credential for queue and private-object access. It is stored outside the source repository.

The local decoder also accepts `.mkv` and `.mov`, but the current bucket MIME allowlist does not include their usual `video/x-matroska` or `video/quicktime` types. Android's AAC/M4A path is compatible; do not assume every local decoder extension can be uploaded through the current API.

## 4. Transcription result schema

The API's segment schema accepts `start`, `end`, `text`, optional `speaker_id` and optional `words`. The local agent writes the required segment fields and speaker labels when diarization is enabled. It currently omits optional word-level timestamps. This is schema-compatible, but not feature-equivalent for word-level navigation.

## 5. Meeting-notes queue — intentionally disabled by default

The queue RPC names and parameter shapes are aligned, but the current API supports `template_id`, template-defined sections and human notes. The local agent currently generates the generic notes contract and does not consume those fields. Letting it claim a template job could mark generic notes as successful when the user requested a template.

For that reason, the Windows launcher now leaves `MEETING_NOTES_BASE_URL` blank by default. Do not enable the local notes queue until template and human-note parity is implemented. The existing API notes worker remains the compatible path for template-based jobs.

## 6. Windows/GPU readiness

Observed on the target Windows machine:

- NVIDIA GeForce RTX 3070, 8 GB VRAM
- NVIDIA driver 610.91; CUDA UMD 13.3
- Idle GPU memory at the supplied check: 635 MiB
- Python 3.13.7
- Ollama has `qwen2.5:7b` installed (4.7 GB on disk); this does not mean it is currently resident in VRAM

The local agent defaults to Faster-Whisper `medium` with `int8_float16` on CUDA and installs CUDA 12 cuBLAS/cuDNN 9 runtime packages in its isolated virtual environment. The driver information is encouraging, but CTranslate2's actual CUDA initialization and a real transcription have not yet been run on this machine.

An 8 GB GPU can become memory-constrained if Whisper and the 7B Ollama model are resident together. Keep meeting notes disabled during the first Samvad/live-chunk exercise and watch `nvidia-smi` during model loading.

## 7. Verification status

- GitHub Actions workflow added for Python 3.13 unit tests and Ruff.
- GitHub Actions run [47482280917](https://github.com/SaurabhT2/meeting-intelligence-local-agent/actions/runs/47482280917) completed successfully: **144 passed, 1 skipped**, Ruff passed, and the PowerShell launcher parsed successfully.
- The skipped test is the optional PostgreSQL migration integration test (`pgserver`/PostgreSQL test dependency is not part of the default CI extras).
- Windows PowerShell launcher, CUDA/CTranslate2 initialization, real audio decoding, private-bucket download and live end-to-end acceptance still require execution on the target Windows machine.
- No production Supabase migration, data change or deployment was performed during this review.

## 8. Next acceptance sequence

1. Pull the latest local-agent `main` on Windows.
2. Run `Start-MeetingWorkspace.ps1 -EnableLiveTranscription -PreflightOnly`. This installs dependencies and verifies CUDA/Supabase/live schema but does not claim or process jobs.
3. Confirm CTranslate2 sees the RTX 3070; then run one short standalone batch transcription from consent-cleared audio.
4. Only after the production queue is checked and processing is explicitly approved, start the worker and run one controlled Android live session.
5. Verify ordered chunk completion and previous-chunk context.
6. Exercise process interruption and retry exhaustion only after the API lease-exhaustion migration is prepared and approved.
7. Verify the final full-recording transcript supersedes the live preview and that the session is associated with the final transcript.

Production migration application and any production data operation remain separate approval steps.
