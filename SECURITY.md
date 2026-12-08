# Security Policy

## Reporting a Vulnerability
Please open a GitHub Security Advisory on this repository rather than filing a public issue.

## Scope & Data Hygiene
- No datasets are committed. The demo and test data are small synthetic records defined in code (`src/assetpulse/demo.py`, `tests/`).
- Public benchmark data (NASA C-MAPSS FD001 and the PocketSphinx test recordings) is downloaded on demand over HTTPS from pinned URLs into gitignored folders and kept only if every file's SHA-256 matches the value recorded in code; sources and checksums are listed in `data/README.md`. Downloads are size-capped, only named archive members are extracted as regular files, and nothing downloaded is executed.
- Audio input (`assetpulse.audio`) accepts only 16 kHz, 16-bit, mono PCM WAV files up to 10 MB and 120 s, validated before decoding. Transcription uses the model bundled in the PocketSphinx wheel and makes no network calls; a test blocks sockets during transcription to check this.
- No credentials, API keys, proprietary employer code, or confidential customer records are committed to this repository. `.env` is gitignored.
- CI installs the optional audio extra, fetches the checksum-verified benchmark recordings, and runs `ruff`, `pytest`, the offline demo, and `pip-audit` on every push to `main` and every pull request; the build fails if `pip-audit` reports a known vulnerability. A separate workflow runs a `gitleaks` secret scan over the full git history on every push and pull request.
- Dependabot checks Python dependencies and GitHub Actions weekly.
