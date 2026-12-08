"""Word error rate (WER) benchmark for the offline PocketSphinx transcriber.

The benchmark uses real recordings with reference transcripts that ship in the PocketSphinx 5.1.1
source distribution on PyPI (``test/data``): five LibriVox read-speech utterances (public domain
audiobook recordings) with the reference text from ``test/data/librivox/transcription``, and the
``goforward.raw`` command utterance whose reference text "go forward ten meters" is the expected
output in PocketSphinx's own test suite. No speech is synthesised.

The source archive is downloaded from a pinned PyPI URL and accepted only if its SHA-256 matches.
Only the listed audio and transcript members are extracted, as regular files, and nothing from the
archive is executed.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import tarfile
import tempfile
import urllib.request
import wave
from pathlib import Path

from assetpulse.audio import CHANNELS, SAMPLE_RATE, SAMPLE_WIDTH_BYTES, transcribe_wav
from assetpulse.cmapss import DataIntegrityError, verify_checksum

SDIST_URL = (
    "https://files.pythonhosted.org/packages/61/e7/13e0e787ff467218de880310d79cba14424f13b87171ac44af0bde1e428c/"
    "pocketsphinx-5.1.1.tar.gz"
)
SDIST_SHA256 = "675778b309a22dfc9b7d37f7621976bba491d2a5f8c59696bd77fd6d07271355"
MAX_SDIST_BYTES = 64 * 1024 * 1024

_PREFIX = "pocketsphinx-5.1.1/test/data/"
LIBRIVOX_IDS = [
    "sense_and_sensibility_01_austen_64kb-0870",
    "sense_and_sensibility_01_austen_64kb-0880",
    "sense_and_sensibility_01_austen_64kb-0890",
    "sense_and_sensibility_01_austen_64kb-0920",
    "sense_and_sensibility_01_austen_64kb-0930",
]
MEMBERS = [f"{_PREFIX}librivox/{u}.wav" for u in LIBRIVOX_IDS] + [
    f"{_PREFIX}librivox/transcription",
    f"{_PREFIX}goforward.raw",
]
GOFORWARD_REFERENCE = "go forward ten meters"
# SHA-256 of the files as kept in the audio directory (goforward.raw wrapped as goforward.wav).
EXTRACTED_SHA256 = {
    "goforward.wav": "97ec638609b9c7eeb616764b4e5713d7ed2d0a8e1a2f8246631d9074d47aaf11",
    "sense_and_sensibility_01_austen_64kb-0870.wav": "b0557cf95c974d930577e58e46b7f068c432a6e3afcc286563d88922b2a5315c",
    "sense_and_sensibility_01_austen_64kb-0880.wav": "fbec491ef00ee734a67f0ee318e98c51c157b479e1629ff4f4426861ecac0414",
    "sense_and_sensibility_01_austen_64kb-0890.wav": "5793ffbdee55fb8bfd284943a6866864c832d9d4accf2661cabd39915c84ee10",
    "sense_and_sensibility_01_austen_64kb-0920.wav": "40882414ef4cc51f3ff7a63bad0c8c87e7f595ffeb8209fbf756c8ebc5c28a59",
    "sense_and_sensibility_01_austen_64kb-0930.wav": "954adbf0b56ac8a148cbe77b39ca18d76b5f2a1e1f405565bd786ce3e68a68b7",
    "transcription": "4cc29e04a6dcd29242893b3ee20470e50b6ace45f4387bb619e5218145c66f99",
}


def normalise(text: str) -> list[str]:
    text = re.sub(r"</?s>", " ", text.lower())
    return re.sub(r"[^a-z' ]+", " ", text).split()


def edit_distance(ref: list[str], hyp: list[str]) -> int:
    """Word-level Levenshtein distance (substitutions + deletions + insertions)."""
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1]


def wer(ref: str, hyp: str) -> float:
    ref_words = normalise(ref)
    if not ref_words:
        raise ValueError("reference transcript is empty")
    return edit_distance(ref_words, normalise(hyp)) / len(ref_words)


def parse_sphinx_transcription(text: str) -> dict[str, str]:
    """Parse lines of the form ``<s> words </s> (utterance_id)``."""
    refs = {}
    for line in text.splitlines():
        m = re.match(r"^\s*(.*?)\s*\(([^()]+)\)\s*$", line)
        if m:
            refs[m.group(2)] = " ".join(normalise(m.group(1)))
    return refs


def _download(url: str, dest: Path, max_bytes: int, timeout: float = 120.0) -> None:
    if not url.startswith("https://"):
        raise DataIntegrityError(f"refusing non-HTTPS URL {url}")
    total = 0
    with open(dest, "wb") as out, urllib.request.urlopen(url, timeout=timeout) as resp:
        while chunk := resp.read(1 << 16):
            total += len(chunk)
            if total > max_bytes:
                raise DataIntegrityError(f"{url} exceeds {max_bytes} bytes")
            out.write(chunk)


def extract_members(archive: Path, dest: Path, members: list[str] = MEMBERS) -> list[Path]:
    """Extract only the named regular-file members, flattened into ``dest``."""
    out = []
    with tarfile.open(archive, "r:gz") as tar:
        for name in members:
            info = tar.getmember(name)
            if not info.isfile():
                raise DataIntegrityError(f"{name} is not a regular file")
            src = tar.extractfile(info)
            target = dest / Path(name).name
            with src, open(target, "wb") as fh:
                shutil.copyfileobj(src, fh)
            out.append(target)
    return out


def raw_to_wav(raw_path: Path, wav_path: Path) -> None:
    """Wrap headerless 16 kHz 16-bit mono PCM in a WAV container (no resampling or other change)."""
    pcm = raw_path.read_bytes()
    with wave.open(str(wav_path), "wb") as w:
        w.setnchannels(CHANNELS)
        w.setsampwidth(SAMPLE_WIDTH_BYTES)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm)


def fetch(dest: str | os.PathLike) -> Path:
    """Download the pinned PocketSphinx sdist, verify it and extract the benchmark audio into ``dest``."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    if all((dest / name).exists() for name in EXTRACTED_SHA256):
        verify_audio_dir(dest)
        return dest
    fd, tmp = tempfile.mkstemp(dir=dest, prefix=".sdist-", suffix=".tar.gz")
    os.close(fd)
    try:
        _download(SDIST_URL, Path(tmp), MAX_SDIST_BYTES)
        verify_checksum(tmp, SDIST_SHA256)
        extract_members(Path(tmp), dest)
    finally:
        os.remove(tmp)
    raw_to_wav(dest / "goforward.raw", dest / "goforward.wav")
    (dest / "goforward.raw").unlink()
    verify_audio_dir(dest)
    return dest


def verify_audio_dir(audio_dir: str | os.PathLike) -> None:
    for name, digest in EXTRACTED_SHA256.items():
        verify_checksum(Path(audio_dir) / name, digest)


def run(audio_dir: str | os.PathLike, transcriber=transcribe_wav, verify: bool = True) -> dict:
    audio_dir = Path(audio_dir)
    if verify:
        verify_audio_dir(audio_dir)
    refs = parse_sphinx_transcription((audio_dir / "transcription").read_text())
    items = [(u, audio_dir / f"{u}.wav", refs[u]) for u in LIBRIVOX_IDS]
    items.append(("goforward", audio_dir / "goforward.wav", GOFORWARD_REFERENCE))
    rows, edits, words, seconds = [], 0, 0, 0.0
    for utt_id, path, ref in items:
        hyp = transcriber(path)
        e = edit_distance(normalise(ref), normalise(hyp))
        n = len(normalise(ref))
        with wave.open(str(path), "rb") as w:
            dur = w.getnframes() / w.getframerate()
        rows.append({"id": utt_id, "seconds": round(dur, 2), "reference": ref, "hypothesis": hyp,
                     "ref_words": n, "word_errors": e, "wer": round(e / n, 4)})
        edits, words, seconds = edits + e, words + n, seconds + dur
    return {
        "engine": "PocketSphinx (bundled en-us acoustic model, en-us.lm.bin language model, default settings)",
        "audio_source": f"PocketSphinx 5.1.1 sdist test/data, sha256 {SDIST_SHA256}",
        "utterances": len(rows),
        "audio_seconds": round(seconds, 2),
        "reference_words": words,
        "word_errors": edits,
        "corpus_wer": round(edits / words, 4),
        "per_utterance": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PocketSphinx WER benchmark on real recordings")
    parser.add_argument("--audio-dir", default="data/external/asr", help="where benchmark audio is kept")
    parser.add_argument("--out", default="results/asr_wer_pocketsphinx.json")
    parser.add_argument("--fetch-only", action="store_true", help="download and verify audio, then stop")
    args = parser.parse_args(argv)
    fetch(args.audio_dir)
    if args.fetch_only:
        print(f"benchmark audio verified in {args.audio_dir}")
        return 0
    import pocketsphinx

    results = run(args.audio_dir)
    results["pocketsphinx_version"] = getattr(pocketsphinx, "__version__", None) or _dist_version()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps({k: v for k, v in results.items() if k != "per_utterance"}, indent=2))
    return 0


def _dist_version() -> str:
    from importlib.metadata import version

    return version("pocketsphinx")


if __name__ == "__main__":
    raise SystemExit(main())
