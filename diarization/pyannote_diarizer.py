"""Optional local speaker diarization with a gated pyannote.audio model."""

from __future__ import annotations  # noqa: I001

import logging
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from diarization.audio_loader import SAMPLE_RATE, load_mono_16k
from models.diarization import DiarizationResult, Speaker, TranscriptSegment
from models.errors import ProcessingError


logger = logging.getLogger(__name__)


def resolve_diarization_device(requested: str, cuda_available: bool) -> str:
    """Map the DIARIZATION_DEVICE setting to a concrete torch device name.

    ``auto`` uses the GPU when PyTorch can see one. An explicit ``cuda`` on a machine
    without a usable CUDA build of PyTorch falls back to the CPU (with a warning) instead of
    failing every job.
    """
    if requested == "cpu":
        return "cpu"
    if cuda_available:
        return "cuda"
    if requested == "cuda":
        logger.warning(
            "DIARIZATION_DEVICE=cuda but this PyTorch build cannot see a GPU; using the CPU. "
            "Install a CUDA build of PyTorch (see README) for much faster diarization."
        )
    return "cpu"


@dataclass(frozen=True, slots=True)
class SpeakerTurn:
    start: float
    end: float
    speaker: str


class PyannoteDiarizer:
    provider_id = "pyannote-audio"

    def __init__(
        self,
        model_name: str,
        hf_token: str,
        device: str = "auto",
        min_speakers: int | None = None,
        max_speakers: int | None = None,
    ) -> None:
        if not hf_token:
            raise ValueError("A Hugging Face token is required for the pyannote model.")
        self.model_name = model_name
        self._hf_token = hf_token
        self._device = device
        self._options = {
            key: value
            for key, value in (("min_speakers", min_speakers), ("max_speakers", max_speakers))
            if value is not None
        }
        self._pipeline: Any | None = None

    def diarize(self, audio_path: Path, segments: list[dict[str, Any]]) -> DiarizationResult:
        try:
            return label_segments(self._detect_turns(audio_path), segments, self.provider_id, self.model_name)
        except ProcessingError:
            raise
        except Exception as exc:
            raise ProcessingError("DIARIZATION_FAILED", retryable=True) from exc

    def _detect_turns(self, audio_path: Path) -> list[SpeakerTurn]:
        pipeline = self._get_pipeline()
        try:
            import torch

            samples = load_mono_16k(audio_path)
            # An in-memory waveform bypasses torchaudio/torchcodec file decoding entirely.
            audio: Any = {"waveform": torch.from_numpy(samples).unsqueeze(0), "sample_rate": SAMPLE_RATE}
        except Exception:
            logger.warning("Could not pre-decode %s; letting pyannote read the file", audio_path.name, exc_info=True)
            audio = str(audio_path)
        output = pipeline(audio, **self._options)
        annotation = getattr(output, "speaker_diarization", output)
        return [
            SpeakerTurn(float(turn.start), float(turn.end), str(speaker))
            for turn, _, speaker in annotation.itertracks(yield_label=True)
        ]

    def _get_pipeline(self) -> Any:
        if self._pipeline is None:
            try:
                import torch
                from pyannote.audio import Pipeline
            except ImportError as exc:
                raise ProcessingError("PYANNOTE_NOT_INSTALLED") from exc
            try:
                pipeline = self._load_pipeline(Pipeline)
                device = resolve_diarization_device(self._device, torch.cuda.is_available())
                pipeline.to(torch.device(device))
                logger.info("Speaker diarization ready: %s on %s", self.model_name, device)
            except Exception as exc:
                logger.error("Diarization model initialization failed: %s", exc)
                raise ProcessingError("DIARIZATION_MODEL_INITIALIZATION_FAILED") from exc
            self._pipeline = pipeline
        return self._pipeline


    def _load_pipeline(self, pipeline_class: Any) -> Any:
        """pyannote.audio 4.x takes ``token=``; 3.x took ``use_auth_token=``."""
        try:
            return pipeline_class.from_pretrained(self.model_name, token=self._hf_token)
        except TypeError:
            return pipeline_class.from_pretrained(self.model_name, use_auth_token=self._hf_token)


def label_segments(
    turns: list[SpeakerTurn],
    segments: list[dict[str, Any]],
    provider: str,
    model: str,
) -> DiarizationResult:
    """Assign each transcript segment to the speaker with the largest time overlap.

    Speakers are renamed speaker_1..n in order of first appearance. Segments are expected in
    time order (as Whisper emits them); an out-of-order segment just rescans from the start.
    """
    turns = sorted(turns, key=lambda t: t.start)
    first_seen: dict[str, float] = {}
    spoken: dict[str, float] = defaultdict(float)
    for turn in turns:
        first_seen[turn.speaker] = min(first_seen.get(turn.speaker, turn.start), turn.start)
        spoken[turn.speaker] += max(0.0, turn.end - turn.start)
    ordered = sorted(first_seen, key=first_seen.__getitem__)
    ids = {raw: f"speaker_{i}" for i, raw in enumerate(ordered, start=1)}

    labelled: list[TranscriptSegment] = []
    lo, previous_start = 0, 0.0
    for item in segments:
        start, end = float(item["start"]), float(item["end"])
        if start < previous_start:
            lo = 0
        previous_start = start
        while lo < len(turns) and turns[lo].end <= start:
            lo += 1
        overlaps: dict[str, float] = defaultdict(float)
        for index in range(lo, len(turns)):
            turn = turns[index]
            if turn.start >= end:
                break
            overlap = min(end, turn.end) - max(start, turn.start)
            if overlap > 0:
                overlaps[turn.speaker] += overlap
        best = max(overlaps, key=overlaps.__getitem__) if overlaps else None
        labelled.append(
            TranscriptSegment(
                start=start, end=end, text=str(item["text"]), speaker_id=ids.get(best) if best else None,
                words=item.get("words") or [],
            )
        )

    speakers = [
        Speaker(speaker_id=ids[raw], label=f"Speaker {i}", speaking_seconds=round(spoken[raw], 2))
        for i, raw in enumerate(ordered, start=1)
    ]
    return DiarizationResult(speakers=speakers, segments=labelled, provider=provider, model=model)
