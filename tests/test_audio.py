import io
import os
import socket
import tarfile
import wave
from pathlib import Path

import pytest

from assetpulse import asr_benchmark as ab
from assetpulse import audio

REPO = Path(__file__).resolve().parents[1]
ASR_DIR = Path(os.environ.get("ASR_AUDIO_DIR", REPO / "data/external/asr"))


def make_wav(path, seconds=0.5, rate=16000, channels=1, width=2):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(width)
        w.setframerate(rate)
        w.writeframes(b"\x00" * int(seconds * rate) * channels * width)
    return path


# ---------- input validation ----------

def test_accepts_16k_mono_pcm(tmp_path):
    info = audio.validate_wav(make_wav(tmp_path / "ok.wav", seconds=1.0))
    assert info.duration_s == pytest.approx(1.0)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"rate": 8000}, "16000 Hz"),
        ({"rate": 44100}, "16000 Hz"),
        ({"channels": 2}, "mono"),
        ({"width": 1}, "16-bit"),
        ({"seconds": 0}, "no audio"),
    ],
)
def test_rejects_wrong_format(tmp_path, kwargs, match):
    with pytest.raises(audio.AudioValidationError, match=match):
        audio.validate_wav(make_wav(tmp_path / "bad.wav", **kwargs))


def test_rejects_non_wav_and_missing(tmp_path):
    fake = tmp_path / "note.wav"
    fake.write_bytes(b"ID3\x03\x00 not really audio")
    with pytest.raises(audio.AudioValidationError, match="RIFF"):
        audio.validate_wav(fake)
    with pytest.raises(audio.AudioValidationError, match="not a file"):
        audio.validate_wav(tmp_path / "missing.wav")


def test_rejects_over_size_and_duration_limits(tmp_path, monkeypatch):
    path = make_wav(tmp_path / "long.wav", seconds=3.0)
    monkeypatch.setattr(audio, "MAX_SECONDS", 2.0)
    with pytest.raises(audio.AudioValidationError, match="limit"):
        audio.validate_wav(path)
    monkeypatch.setattr(audio, "MAX_SECONDS", 120.0)
    monkeypatch.setattr(audio, "MAX_BYTES", 1000)
    with pytest.raises(audio.AudioValidationError, match="bytes"):
        audio.validate_wav(path)


# ---------- audio to work-order pipeline ----------

def test_pipeline_feeds_transcript_to_extractor(tmp_path):
    wav = make_wav(tmp_path / "note.wav")
    transcript, wo = audio.work_order_from_audio(wav, transcriber=lambda p: "smoke and arcing at tx-204")
    assert transcript == "smoke and arcing at tx-204"
    assert wo.asset_id == "TX-204"
    assert wo.severity == "critical"


def test_pipeline_validates_before_transcribing(tmp_path):
    called = []
    bad = make_wav(tmp_path / "bad.wav", rate=8000)
    with pytest.raises(audio.AudioValidationError):
        audio.work_order_from_audio(bad, transcriber=lambda p: called.append(p) or "x")
    assert called == []


def test_pipeline_rejects_empty_transcript(tmp_path):
    with pytest.raises(audio.AudioValidationError, match="no speech"):
        audio.work_order_from_audio(make_wav(tmp_path / "n.wav"), transcriber=lambda p: "")


# ---------- WER benchmark helpers ----------

def test_edit_distance_and_wer():
    assert ab.edit_distance(["a", "b", "c"], ["a", "b", "c"]) == 0
    assert ab.edit_distance(["a", "b", "c"], ["a", "x", "c"]) == 1
    assert ab.edit_distance(["a", "b", "c"], ["a", "c"]) == 1
    assert ab.edit_distance(["a", "b"], ["a", "b", "c", "d"]) == 2
    assert ab.wer("Go forward, ten meters.", "go forward ten years") == pytest.approx(0.25)
    with pytest.raises(ValueError):
        ab.wer("", "x")


def test_parse_sphinx_transcription():
    refs = ab.parse_sphinx_transcription("<s> he was not </s> (utt-1)\n<s> go forward </s> (utt-2)\n")
    assert refs == {"utt-1": "he was not", "utt-2": "go forward"}


def test_extract_members_rejects_links_and_extracts_only_named(tmp_path):
    archive = tmp_path / "a.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for name, data in [("pkg/keep.txt", b"keep"), ("pkg/other.txt", b"other")]:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        link = tarfile.TarInfo("pkg/link")
        link.type = tarfile.SYMTYPE
        link.linkname = "/etc/passwd"
        tar.addfile(link)
    out = tmp_path / "out"
    out.mkdir()
    assert ab.extract_members(archive, out, ["pkg/keep.txt"]) == [out / "keep.txt"]
    assert os.listdir(out) == ["keep.txt"]
    with pytest.raises(ab.DataIntegrityError):
        ab.extract_members(archive, out, ["pkg/link"])


def test_raw_to_wav_wraps_pcm_unchanged(tmp_path):
    raw = tmp_path / "a.raw"
    raw.write_bytes(b"\x01\x00" * 16000)
    ab.raw_to_wav(raw, tmp_path / "a.wav")
    info = audio.validate_wav(tmp_path / "a.wav")
    assert info.frames == 16000
    with wave.open(str(tmp_path / "a.wav"), "rb") as w:
        assert w.readframes(w.getnframes()) == raw.read_bytes()


def test_benchmark_arithmetic_with_stub_transcriber(tmp_path):
    lines = [f"<s> one two three four </s> ({u})" for u in ab.LIBRIVOX_IDS]
    (tmp_path / "transcription").write_text("\n".join(lines) + "\n")
    for u in ab.LIBRIVOX_IDS:
        make_wav(tmp_path / f"{u}.wav")
    make_wav(tmp_path / "goforward.wav")
    out = ab.run(tmp_path, transcriber=lambda p: "one two three", verify=False)
    assert out["utterances"] == 6
    assert out["reference_words"] == 5 * 4 + 4
    assert out["word_errors"] == 5 * 1 + 4
    assert out["corpus_wer"] == round(9 / 24, 4)


def test_committed_wer_results_are_consistent():
    import json

    r = json.loads((REPO / "results" / "asr_wer_pocketsphinx.json").read_text())
    rows = r["per_utterance"]
    assert r["utterances"] == len(rows) == 6
    assert r["reference_words"] == sum(x["ref_words"] for x in rows)
    assert r["word_errors"] == sum(x["word_errors"] for x in rows)
    assert r["corpus_wer"] == round(r["word_errors"] / r["reference_words"], 4)
    for x in rows:
        assert ab.edit_distance(ab.normalise(x["reference"]), ab.normalise(x["hypothesis"])) == x["word_errors"]


# ---------- integration: only with the audio extra installed ----------

def _block_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("network access attempted during transcription")

    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


def test_integration_transcribes_offline(tmp_path, monkeypatch):
    pytest.importorskip("pocketsphinx")
    _block_network(monkeypatch)
    assert isinstance(audio.transcribe_wav(make_wav(tmp_path / "silence.wav", seconds=1.0)), str)


@pytest.mark.skipif(not (ASR_DIR / "goforward.wav").exists(), reason="benchmark audio not fetched")
def test_integration_real_recording_to_work_order(monkeypatch):
    pytest.importorskip("pocketsphinx")
    ab.verify_audio_dir(ASR_DIR)
    _block_network(monkeypatch)
    transcript, wo = audio.work_order_from_audio(ASR_DIR / "goforward.wav")
    assert transcript == "go forward ten meters"
    assert wo.severity == "normal"
    assert wo.symptom == "go forward ten meters"
