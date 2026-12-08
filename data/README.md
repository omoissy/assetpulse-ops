# Data provenance

No datasets are committed. The scripts below download public data, verify each file's SHA-256 and
structure, and store it under gitignored folders (`data/raw/`, `data/external/`). Downloaded files are
parsed as data only; nothing in them is executed.

## NASA C-MAPSS FD001 (turbofan engine degradation simulation)

- Origin: NASA Ames Prognostics Center of Excellence, "Turbofan Engine Degradation Simulation Data
  Set" (Saxena et al., 2008). Released by NASA as a US government work.
- Fetched from: the public GitHub mirror `edwardzjl/CMAPSSData`, pinned to commit
  `ed40e40e38f95fcfb84a8f48972a3f22a46fbb1d` (the NASA hosts were not reachable from the build
  machine). The same three files from a second mirror, `jiaxiang-cheng/PyTorch-Transformer-for-RUL-Prediction`
  at commit `dcb137fe50277307a954f4e530e3f68bc7016070` (`CMAPSSData/`), produced identical SHA-256 values.
- Command: `make cmapss-download` (code: `src/assetpulse/cmapss.py`).
- Checks: SHA-256 match, then shape (train 20,631 x 26 across 100 engines, test 13,096 x 26 across 100
  engines, RUL 100 values), finite numeric values, and contiguous cycles per engine.

| File | SHA-256 |
|---|---|
| `train_FD001.txt` | `963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8` |
| `test_FD001.txt` | `3cda7109ce17bafb5443f2ac926cfcf88154b941b8c4cf95eb55d1ddd6f52851` |
| `RUL_FD001.txt` | `a19c8ec94931949d0485bdc35118206e9c81c4547b422efb9cf86f4ceddbceca` |

## Speech recordings for the WER benchmark

- Source: the PocketSphinx 5.1.1 source archive on PyPI (`pocketsphinx-5.1.1.tar.gz`, SHA-256
  `675778b309a22dfc9b7d37f7621976bba491d2a5f8c59696bd77fd6d07271355`), BSD-style licence, Carnegie Mellon University.
- Files used: five LibriVox read-speech utterances from `test/data/librivox/` (LibriVox recordings are
  public domain) with their reference text from `test/data/librivox/transcription`, and
  `test/data/goforward.raw` (headerless 16 kHz 16-bit mono PCM, wrapped in a WAV header without other
  change) with the reference "go forward ten meters" that PocketSphinx's own tests expect.
- Command: `make asr-fetch` (code: `src/assetpulse/asr_benchmark.py`). Only those named members are
  extracted, as regular files; links are rejected. The extracted files are checked against the SHA-256
  values in `EXTRACTED_SHA256` in that module.
