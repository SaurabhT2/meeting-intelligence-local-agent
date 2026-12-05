"""Decode any supported audio file to 16 kHz mono float32 with PyAV.

pyannote.audio can read files itself, but that path relies on torchaudio/torchcodec and an
FFmpeg install, which is the usual failure on Windows (and AAC ``.m4a`` is exactly what the
mobile apps upload). PyAV already ships FFmpeg and is a dependency of faster-whisper, so
decoding here removes that class of failure and lets us hand pyannote an in-memory waveform.
"""

from __future__ import annotations

from pathlib import Path

SAMPLE_RATE = 16_000


def load_mono_16k(path: Path):
    """Return the first audio stream as a 1-D float32 numpy array at 16 kHz."""
    import av
    import numpy as np

    resampler = av.AudioResampler(format="flt", layout="mono", rate=SAMPLE_RATE)
    chunks: list = []
    with av.open(str(path)) as container:
        stream = next((s for s in container.streams if s.type == "audio"), None)
        if stream is None:
            raise ValueError("The file has no audio stream.")
        for frame in container.decode(stream):
            for converted in resampler.resample(frame):
                chunks.append(converted.to_ndarray().reshape(-1))
        for converted in resampler.resample(None):  # flush the resampler
            chunks.append(converted.to_ndarray().reshape(-1))
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32, copy=False)
