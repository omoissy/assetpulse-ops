# AssetPulse Ops

Predictive maintenance tied directly to operational decisions: failure risk, MILP crew/spares scheduling with cost-to-serve SLA penalties, and structured field work-order extraction. Reuses patterns from [`omoissy/plantpulse`](https://github.com/omoissy/plantpulse) and [`omoissy/nyc311-streaming-pipeline`](https://github.com/omoissy/nyc311-streaming-pipeline).

## What Is Built (Phase 1–2 MVP)
- **Failure Risk & RUL Scoring (`src/assetpulse/rul.py`):** Heuristic 30-day failure risk score and estimated remaining useful life from transformer/industrial telemetry (oil temperature, dissolved H2, age). This is a rule-based score with hand-set logistic coefficients, not a trained model: features are z-scored within the scored batch, the output is a relative risk ranking rather than a calibrated probability, and no accuracy against observed failures has been measured.
- **MILP Crew & Spares Scheduler (`src/assetpulse/scheduler.py`):** Optimizes maintenance schedules under crew-hour and spare-parts constraints with explicit SLA outage penalty and travel cost-to-serve vs. a nearest-job heuristic.
- **Field Work-Order Extraction (`src/assetpulse/workorder.py`):** Rule-based, Pydantic-validated extraction of a structured work order (asset ID, severity, recommended action) from a field technician's text note or transcript. Audio input is not supported yet.

## Reproduce
```bash
make install
make test
make demo
```

## Planned Next Phases
- Streaming Redpanda/Spark lakehouse integration + NASA C-MAPSS / IMS / Volve connectors
- Multi-depot vehicle routing with OpenStreetMap road networks
- Speech-to-text for field voice notes (Whisper) with WER benchmarks
- Trained and validated failure/RUL model to replace the heuristic score
