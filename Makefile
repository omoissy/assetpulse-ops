.PHONY: install install-audio test lint demo cmapss-download rul-benchmark asr-fetch asr-benchmark

install:
	pip install -e ".[dev]"

install-audio:
	pip install -e ".[dev,audio]"

test:
	pytest -q

lint:
	ruff check src tests

demo:
	PYTHONPATH=src python3 -m assetpulse.demo

# NASA C-MAPSS FD001: download with SHA-256 and shape checks, then train and evaluate the RUL model.
cmapss-download:
	PYTHONPATH=src python3 -m assetpulse.cmapss --dest data/raw/cmapss

rul-benchmark: cmapss-download
	PYTHONPATH=src python3 -m assetpulse.rul_model --data data/raw/cmapss --out results/cmapss_fd001_rul.json

# PocketSphinx WER benchmark on recordings from the PocketSphinx 5.1.1 source archive (needs .[audio]).
asr-fetch:
	PYTHONPATH=src python3 -m assetpulse.asr_benchmark --fetch-only --audio-dir data/external/asr

asr-benchmark:
	PYTHONPATH=src python3 -m assetpulse.asr_benchmark --audio-dir data/external/asr --out results/asr_wer_pocketsphinx.json
