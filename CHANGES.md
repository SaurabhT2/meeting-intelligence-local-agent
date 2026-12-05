# Changes in 2.0.0

**API-owned orchestration; local inference only.** This is a breaking architecture cutover. The Local Agent no longer connects to Supabase directly and no longer owns queue state, retries, persistence, meeting-notes generation or assistant workflows.

- The agent authenticates to the API task broker using `API_BASE_URL` and `LOCAL_AGENT_TOKEN`.
- The API claims transcription/live-chunk work, owns leases and retry state, issues short-lived signed audio URLs, validates results and persists transcripts.
- The agent retains only local Faster-Whisper/CUDA execution and optional pyannote diarization; it sends heartbeat, completion and failure events back to the API.
- Direct Supabase adapters, local Supabase SQL bootstrap, and the local notes-generation pipeline have been removed.
- The launcher migrates an existing `worker.env`: it prompts for API credentials and removes the old Supabase service-role key from that local file.
- The API broker must be deployed and configured with the same high-entropy `LOCAL_AGENT_TOKEN` before upgrading the running PC agent. No cloud inference fallback is introduced.

---
# Changes in 1.3.1

Fixes for meeting-notes jobs that failed or lost their result, found in a real agent log. Not related to live
transcription or diarization; no schema, RPC or contract changes.

- **Notes no longer fail on small slips by the language model.** `qwen2.5:7b` returned `status: null` and
  participants as `{"label": "speaker_1", "name": null}` objects, which the strict schema rejected
  (`MEETING_NOTES_INVALID_OUTPUT`, a full retry of about a minute each). A new `notes/sanitize.py` repairs the *form*
  of the output before validation: nulls become defaults, objects become names, stray keys are dropped, fenced or
  chatty JSON is unwrapped, `"12.5s"` / `"1:05"` timestamps are understood, and only real `YYYY-MM-DD` dates survive.
  It never invents content, and the stored contract (`MeetingNotes`) is still strict.
- **Clearer prompt.** It now states the exact types the model got wrong and shows the expected shape, and speakers
  are given to the model as plain names instead of raw objects it could copy.
- **A network blip no longer throws away finished work.** A `getaddrinfo failed` (DNS) error while saving a job's
  result used to discard it, leave the job leased and redo the whole generation later. Saving the outcome of any
  job (transcription, notes or live chunk) now retries transient network and 5xx errors for about 80 s while the
  lease heartbeat keeps running, then logs a clear message instead of a stack trace. Client errors (4xx) still fail
  loudly.

---

# Changes in 1.3.0

**Live transcription (near-real-time).** While the phone records it streams ~30 s AAC chunks; the agent
transcribes them in order and the phone shows the text a few seconds after each chunk. The finished recording is
still transcribed in full by the normal job, with speaker labels, and replaces the live text.
Off by default; everything is additive and existing queues, RPCs and tables are unchanged.

- **`sql/001_live_transcription.sql`** (run once in Supabase): `live_sessions`, `live_chunks`, row-level security
  (a user only sees and creates their own rows, cannot write results or touch other folders), a storage policy for
  `live/<user>/...` uploads and four service-role-only functions (`claim_live_chunk`, `renew_live_chunk_lease`,
  `complete_live_chunk`, `fail_live_chunk`). Tested against a real Postgres in `tests/test_live_sql.py`.
- A third queue, `live-transcription`, listed first so chunks get the first turn. It shares the **one loaded
  Whisper model** with batch jobs, feeds the end of the previous chunk to Whisper as context, locks in the detected
  language after a confident first chunk, and never invents text for silence.
- `.aac` (ADTS) is now an accepted audio extension.
- `Start-MeetingWorkspace.ps1 -EnableLiveTranscription` / `-DisableLiveTranscription`; the preflight verifies the
  tables and functions exist and says exactly what to run if they do not.

## Known limits of live transcription
- Chunks are transcribed in order per session, but the agent still works one job at a time. A long batch
  transcription delays live chunks until it finishes.
- Live text carries no speaker labels (diarization needs the whole file); they appear in the final transcript.
- Latency is roughly one chunk (30 s) plus upload and inference time, not word-by-word captions.

---

# Changes in 1.2.0

Speaker labels (diarization) can now be switched on with one command and no longer put transcripts at risk.
Queue RPC names/parameters and the Supabase schema are unchanged; diarization is still **off by default**.

- **`Start-MeetingWorkspace.ps1 -EnableDiarization`** asks once for a Hugging Face token, stores it in `worker.env`,
  installs the `diarization` extra and turns `DIARIZATION_ENABLED` on. `-DisableDiarization` turns it off again.
- **Fixed an install that could never work:** the `diarization` extra pinned `pyannote.audio` 3.x, which passes the
  removed `use_auth_token` argument to `huggingface-hub`, pinned to 1.x in the `gpu` extra. It now requires
  `pyannote.audio>=4.0.4,<5`, and the diarizer passes `token=` (falling back to `use_auth_token=` for 3.x).
- **A diarization failure no longer fails the job.** The transcript is delivered without speaker labels and the
  error is logged. Previously one pyannote problem discarded a finished transcript.
- **Audio is decoded with PyAV** and handed to pyannote as an in-memory waveform, so AAC `.m4a` uploads from the
  mobile apps no longer depend on torchaudio/torchcodec/FFmpeg being installed.
- `DIARIZATION_DEVICE` accepts `auto` (new default): GPU when PyTorch can see one, otherwise CPU. An explicit `cuda`
  without a usable GPU now falls back to CPU with a warning instead of failing.
- **Preflight** verifies, when diarization is enabled, that `pyannote.audio` is installed and that the token can
  read the gated model and its companion `pyannote/segmentation-3.0` (a clear message if the conditions have not
  been accepted), instead of every job failing later.

## Known limits
- A segment is labelled with the one speaker who talks the longest within it; a segment that spans two speakers is
  not split.
- Diarization runs on the finished file, so it cannot label a live (streaming) transcript.
- The default Windows PyTorch wheel is CPU-only; see the README for the CUDA build.

---

# Changes in 1.1.0

Refactor for clean responsibilities and a leaner runtime. Queue RPC names/parameters, Supabase schema,
`worker.env` keys and defaults are unchanged.

## Structure
- Removed API-side leftovers the worker never used: `InMemoryJobRepository`, repository ABC, upload/cancel/sync methods,
  CORS/JWT/`job_store_backend`/size settings, `Health*`/`Meta*`/upload/request models, `object_exists`,
  `create_upload_url`, unused `max_transcript_chars` setting.
- Fixed inverted layering: `transcription/` no longer imports `worker/` or `integrations/`; claimed-job types live in
  `models/`; the queue→engine adapter moved to `worker/transcription_processor.py`.
- One generic `QueueWorker` replaces two near-identical worker classes; one `LeaseHeartbeat` replaces two heartbeat loops.
- One Supabase connection pool (`SupabaseClient`) replaces three separately configured HTTP clients.
- Notes domain split from the HTTP client: `notes/` (prompts, chunking, merging, generator) vs `integrations/llm/`.
- `get_meeting` moved off the job repository into `SupabaseMeetingRepository`; diarization got its own package.
- `Settings` moved to `worker/config.py`; secrets are `SecretStr`; consistency is validated once at startup.
- CLI split into small functions; console presentation moved out of `environment_check`.

## Behaviour changes (please review)
1. **Resilient loop:** a Supabase/network error no longer kills the agent. It is logged, the failing queue is skipped
   for that tick, and the loop backs off. One broken queue cannot starve the other.
2. **Lease renewal tolerates blips:** only a real lease loss discards a job's result; transient renewal errors are
   logged and retried. Failing to save an outcome because the lease expired is logged, not fatal.
3. **Notes error codes** are now stable. `MEETING_NOT_FOUND` and `MEETING_TRANSCRIPT_EMPTY` are unchanged; other
   failures previously stored raw exception text and now use `MEETING_NOTES_TRANSCRIPT_TOO_LONG`,
   `MEETING_NOTES_INVALID_OUTPUT`, `MEETING_NOTES_LLM_UNAVAILABLE`. Invalid/malformed model output is now
   **retryable** (it was permanent), bounded by `max_attempts`.
4. **Notes prompt** no longer sends each segment twice (inline text and a JSON copy); timestamps and speaker labels
   stay inline. Roughly halves prompt size for chunked meetings. System prompt wording adjusted accordingly.
5. **Unsupported model/audio is rejected before download and model load.** The worker now accepts the same Whisper
   model list as the CLI (adds `.en` variants and `large-v1`).
6. **Claim robustness:** claimed jobs parse only the fields used, so a new enum value in the queue table can no longer
   leave a freshly claimed job unparseable and stuck until lease expiry.
7. **Media duration via PyAV**; no FFmpeg on PATH needed. Zero-byte downloads fail with `AUDIO_FILE_EMPTY`.
8. **Logging:** no duplicate console lines for engine logs; `worker.log` rotates; engine DEBUG no longer reaches the console.
9. **Diarization:** speaker assignment is linear-time instead of segments × turns.
10. **Config:** the implicit `.env` in the working directory is no longer read (only the launcher's `worker.env`);
    empty values count as unset; `DIARIZATION_HF_TOKEN` is required when diarization is enabled.
11. **Timestamp fix:** `.9996 s` no longer renders as an invalid `…:00.1000`.
12. **Launcher:** skips `pip` unless `pyproject.toml` changed (`-Reinstall` forces it); file check updated.
    *The PowerShell script could not be executed in the refactoring environment — please smoke-test it once.*
