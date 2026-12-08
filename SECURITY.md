# Security Policy

## Reporting a Vulnerability
Please open a GitHub Security Advisory on this repository rather than filing a public issue.

## Scope & Data Hygiene
- No datasets are committed. The demo and test data are small synthetic records defined in code (`src/assetpulse/demo.py`, `tests/`).
- No credentials, API keys, proprietary employer code, or confidential customer records are committed to this repository. `.env` is gitignored.
- CI runs `ruff`, `pytest`, the offline demo, and `pip-audit` on every push to `main` and every pull request; the build fails if `pip-audit` reports a known vulnerability. A separate workflow runs a `gitleaks` secret scan over the full git history on every push and pull request.
- Dependabot checks Python dependencies and GitHub Actions weekly.
