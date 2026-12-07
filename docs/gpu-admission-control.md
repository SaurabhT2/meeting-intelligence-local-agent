# Local GPU admission control

The Local Agent keeps its existing priority and bounded-fairness scheduler. An optional VRAM gate can defer a GPU-backed queue claim until the selected NVIDIA GPU has enough free memory.

## Safe default

GPU admission is **disabled by default** (`GPU_MIN_FREE_MIB=0`). The worker does not guess how much VRAM a model needs and does not enable concurrent inference. Existing serial execution is unchanged.

## Enable only after measuring

1. On the target Windows/WSL workstation, load the intended Whisper model and the interactive model together.
2. Run the API repository's `scripts/measure_gpu_vram.py` during representative long-transcription and interactive workloads.
3. Determine a conservative minimum free-memory headroom from the measured peaks and workload variance.
4. Start the Local Agent with the measured threshold, for example:

   ```powershell
   .\Start-MeetingWorkspace.ps1 -GpuMinFreeMiB 2048 -GpuIndex 0
   ```

   The example value is illustrative only; do not copy it without measuring the target GPU.

5. Omit `-GpuMinFreeMiB` to preserve the saved setting. Pass `-GpuMinFreeMiB 0` to disable the gate.

When enabled, the scheduler queries `nvidia-smi` before claiming a job. If free VRAM is below the threshold, telemetry is malformed, or the probe fails, the scheduler does not claim work. It retries on the normal idle-backoff cycle. No measurement is uploaded and no cloud service is used.

## Scope and acceptance

- This is admission control, not preemption. A running inference job is allowed to finish.
- It does not change the one-job-at-a-time execution model.
- The threshold is a static operator-supplied headroom value; adaptive profiling and model-specific estimates remain future work.
- Full acceptance requires workstation measurements, queue-wait observations, and a long transcription plus interactive workload. CI tests cover parsing, fail-closed behavior and scheduler dispatch only.