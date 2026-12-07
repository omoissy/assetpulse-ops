# AssetPulse Ops

Predictive maintenance tied directly to operational decisions: failure risk, MILP crew/spares scheduling with cost-to-serve SLA penalties, and structured field work-order extraction. Reuses patterns from [`omoissy/plantpulse`](https://github.com/omoissy/plantpulse) and [`omoissy/nyc311-streaming-pipeline`](https://github.com/omoissy/nyc311-streaming-pipeline).

## What Is Built (Phase 1–2 MVP)
- **Failure Risk & RUL Scoring (`src/assetpulse/rul.py`):** Scores 30-day failure probability and estimated remaining useful life from transformer/industrial telemetry.
- **MILP Crew & Spares Scheduler (`src/assetpulse/scheduler.py`):** Optimizes maintenance schedules under crew-hour and spare-parts constraints with explicit SLA outage penalty and travel cost-to-serve vs. a nearest-job heuristic.
- **Field Voice-to-Work-Order (`src/assetpulse/workorder.py`):** Pydantic-validated structured work-order extraction (with optional `[audio]` extra for `faster-whisper` so core CI stays fast).

## Reproduce
```bash
make install
make test
make demo
```

## Planned Next Phases
- Streaming Redpanda/Spark lakehouse integration + NASA C-MAPSS / IMS / Volve connectors
- Multi-depot vehicle routing with OpenStreetMap road networks and Whisper WER benchmarks
