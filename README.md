# AssetPulse Ops

Predictive maintenance tied directly to operational decisions: failure risk, MILP crew/spares scheduling with cost-to-serve SLA penalties, and structured field work-order extraction. Reuses patterns from [`omoissy/plantpulse`](https://github.com/omoissy/plantpulse) and [`omoissy/nyc311-streaming-pipeline`](https://github.com/omoissy/nyc311-streaming-pipeline).

## What Is Built (Phase 1–2 MVP)
- **Failure Risk & RUL Scoring (`src/assetpulse/rul.py`):** Heuristic 30-day failure risk score and estimated remaining useful life from transformer/industrial telemetry (oil temperature, dissolved H2, age). This is a rule-based score with hand-set logistic coefficients, not a trained model: features are z-scored within the scored batch, the output is a relative risk ranking rather than a calibrated probability, and no accuracy against observed failures has been measured.
- **MILP Crew & Spares Scheduler (`src/assetpulse/scheduler.py`):** Optimizes maintenance schedules under crew-hour and spare-parts constraints with explicit SLA outage penalty and travel cost-to-serve vs. a nearest-job heuristic.
- **Field Work-Order Extraction (`src/assetpulse/workorder.py`):** Rule-based, Pydantic-validated extraction of a structured work order (asset ID, severity, recommended action) from a field technician's text note or transcript.
- **Trained RUL Benchmark Model on NASA C-MAPSS FD001 (`src/assetpulse/rul_model.py`, `src/assetpulse/cmapss.py`):** scikit-learn `HistGradientBoostingRegressor` trained on the FD001 turbofan run-to-failure data with the RUL target capped at 125 cycles, 14 informative sensors plus backward-looking 10-cycle rolling mean and standard deviation per engine (43 features). Validation splits by engine id (80 train, 20 held-out engines, none shared). The model is then refit on all 100 training engines and scored on the last cycle of each of the 100 official test engines against `RUL_FD001.txt`. Data is downloaded with pinned URLs and accepted only after SHA-256 and shape checks (see [`data/README.md`](data/README.md)). This is a turbofan benchmark model: it does not replace the transformer heuristic above, which stays a heuristic until labelled transformer failure data is available.
- **Optional Offline Voice-Note Input (`src/assetpulse/audio.py`, `pip install ".[audio]"`):** transcribes a 16 kHz, 16-bit, mono PCM WAV file with PocketSphinx (US English model bundled in the wheel, no network access at runtime) and feeds the transcript into the work-order extractor. Files are rejected before decoding if they are not RIFF/WAVE PCM, not 16 kHz mono 16-bit, empty, larger than 10 MB or longer than 120 s. Spoken asset IDs are not normalised, so a voice note usually yields `asset_id="UNKNOWN"` unless the transcript contains a token such as `TX-101`.

## Measured Results
Produced by the code in this repository and committed as JSON in [`results/`](results/).

| Benchmark | Data | Result |
|---|---|---|
| RUL model, official FD001 test set | 100 test engines vs `RUL_FD001.txt` | RMSE 19.45 cycles, PHM08 score 850.0 |
| Same predictions, true RUL also capped at 125 | 100 test engines | RMSE 18.30, PHM08 score 791.1 |
| RUL model, engine-level validation | 20 held-out training engines, all 4,269 cycles, capped target | RMSE 15.95 |
| Reference: predict the mean capped training RUL | 100 test engines vs `RUL_FD001.txt` | RMSE 43.07 |
| PocketSphinx speech-to-text WER | 6 real recordings (27.5 s, 75 reference words) from the PocketSphinx 5.1.1 source archive | 26.7% (20 word errors) |

The WER sample is tiny and is read speech (five LibriVox utterances plus one short command), not field audio, so it is not an estimate of accuracy on technicians' voice notes. Reference and hypothesis are compared after lower-casing and removing punctuation only (for example "mister" vs "mr" counts as an error). Per-utterance transcripts are in [`results/asr_wer_pocketsphinx.json`](results/asr_wer_pocketsphinx.json).

## Reproduce
```bash
make install          # core + dev tools (adds scikit-learn for the RUL model)
make test
make demo
make rul-benchmark    # download and verify C-MAPSS FD001, train, write results/cmapss_fd001_rul.json
make install-audio    # optional PocketSphinx extra
make asr-fetch        # download and verify the benchmark recordings
make asr-benchmark    # write results/asr_wer_pocketsphinx.json
```
Tests that need the downloaded C-MAPSS files or the benchmark recordings skip when those files are absent; CI fetches the recordings and runs the audio integration tests.

## Planned Next Phases
- Streaming Redpanda/Spark lakehouse integration + streaming NASA C-MAPSS / IMS / Volve connectors (FD001 currently has a batch loader only)
- Multi-depot vehicle routing with OpenStreetMap road networks
- Trained and validated failure model for transformer telemetry, once labelled transformer failure data is available, to replace the heuristic score
- WER evaluation on recorded field voice notes and spoken asset-ID normalisation
