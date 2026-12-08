"""Optional offline speech-to-text for field voice notes, feeding the work-order extractor.

Requires the ``audio`` extra (``pip install ".[audio]"``), which installs PocketSphinx. PocketSphinx
ships its US English acoustic model, language model and dictionary inside the wheel, so transcription
runs fully offline and never opens a network connection.

Accepted input: an uncompressed PCM WAV file, 16-bit, mono, 16 kHz, at most ``MAX_BYTES`` on disk and
``MAX_SECONDS`` long. Anything else is rejected before decoding.
"""

from __future__ import annotations

import os
import wave
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from assetpulse.workorder import WorkOrder, parse_field_transcript

SAMPLE_RATE = 16000
SAMPLE_WIDTH_BYTES = 2
CHANNELS = 1
MAX_BYTES = 10 * 1024 * 1024
MAX_SECONDS = 120.0


class AudioValidationError(ValueError):
    """Raised when an audio file does not meet the accepted format or limits."""


@dataclass(frozen=True)
class AudioInfo:
    path: Path
    frames: int
    duration_s: float


def validate_wav(path: str | os.PathLike) -> AudioInfo:
    """Check size, container, encoding, channels, sample rate and duration without decoding speech."""
    p = Path(path)
    if not p.is_file():
        raise AudioValidationError(f"{p} is not a file")
    size = p.stat().st_size
    if size > MAX_BYTES:
        raise AudioValidationError(f"{p} is {size} bytes, limit is {MAX_BYTES}")
    with open(p, "rb") as fh:
        header = fh.read(12)
    if len(header) < 12 or header[:4] != b"RIFF" or header[8:12] != b"WAVE":
        raise AudioValidationError(f"{p} is not a RIFF/WAVE file")
    try:
        with wave.open(str(p), "rb") as w:
            channels, width, rate, frames = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
            comptype = w.getcomptype()
    except (wave.Error, EOFError) as exc:
        raise AudioValidationError(f"{p} is not a readable PCM WAV file: {exc}") from exc
    if comptype != "NONE":
        raise AudioValidationError(f"{p} is compressed ({comptype}); only PCM is accepted")
    if channels != CHANNELS:
        raise AudioValidationError(f"{p} has {channels} channels; mono is required")
    if width != SAMPLE_WIDTH_BYTES:
        raise AudioValidationError(f"{p} is {8 * width}-bit; 16-bit is required")
    if rate != SAMPLE_RATE:
        raise AudioValidationError(f"{p} is sampled at {rate} Hz; {SAMPLE_RATE} Hz is required")
    if frames == 0:
        raise AudioValidationError(f"{p} contains no audio")
    duration = frames / float(rate)
    if duration > MAX_SECONDS:
        raise AudioValidationError(f"{p} is {duration:.1f} s long, limit is {MAX_SECONDS:.0f} s")
    return AudioInfo(p, frames, duration)


@lru_cache(maxsize=1)
def _decoder():
    try:
        from pocketsphinx import Decoder
    except ImportError as exc:  # pragma: no cover - exercised only without the extra
        raise ImportError('Audio input needs the optional extra: pip install ".[audio]"') from exc
    # Default config uses the en-us model bundled in the wheel; logs are discarded.
    return Decoder(samprate=SAMPLE_RATE, logfn=os.devnull)


def transcribe_wav(path: str | os.PathLike) -> str:
    """Transcribe a validated 16 kHz mono WAV file offline. Returns lower-case words, possibly empty."""
    info = validate_wav(path)
    with wave.open(str(info.path), "rb") as w:
        pcm = w.readframes(info.frames)
    decoder = _decoder()
    decoder.start_utt()
    decoder.process_raw(pcm, full_utt=True)
    decoder.end_utt()
    hyp = decoder.hyp()
    return hyp.hypstr.strip() if hyp is not None else ""


def work_order_from_audio(path: str | os.PathLike, transcriber=transcribe_wav) -> tuple[str, WorkOrder]:
    """Transcribe a field voice note and extract a schema-validated work order from the transcript."""
    validate_wav(path)
    transcript = transcriber(path)
    if not transcript:
        raise AudioValidationError(f"no speech recognised in {path}")
    return transcript, parse_field_transcript(transcript)
