from __future__ import annotations

import json

import pandas as pd

from assetpulse.rul import score_failure_risk
from assetpulse.scheduler import schedule_maintenance
from assetpulse.workorder import parse_field_transcript


def run_demo() -> dict:
    telemetry = pd.DataFrame(
        [
            {"asset_id": "TX-101", "oil_temp_c": 94.0, "h2_ppm": 410, "age_years": 26, "crew_hours": 8.0, "spares_needed": 1, "travel_cost_usd": 1200, "repair_cost_usd": 8000, "sla_outage_penalty_usd": 180000},
            {"asset_id": "TX-102", "oil_temp_c": 65.0, "h2_ppm": 45, "age_years": 12, "crew_hours": 6.0, "spares_needed": 1, "travel_cost_usd": 300, "repair_cost_usd": 5000, "sla_outage_penalty_usd": 60000},
            {"asset_id": "TX-103", "oil_temp_c": 88.0, "h2_ppm": 320, "age_years": 22, "crew_hours": 7.0, "spares_needed": 1, "travel_cost_usd": 900, "repair_cost_usd": 7000, "sla_outage_penalty_usd": 150000},
            {"asset_id": "TX-104", "oil_temp_c": 61.0, "h2_ppm": 30, "age_years": 9, "crew_hours": 5.0, "spares_needed": 0, "travel_cost_usd": 200, "repair_cost_usd": 2500, "sla_outage_penalty_usd": 25000},
        ]
    )
    scored = score_failure_risk(telemetry)
    sched = schedule_maintenance(scored, crew_hours_budget=16.0, spare_units_available=2)
    wo = parse_field_transcript("Field note on TX-101: oil overheat and elevated dissolved gas observed.")

    out = {
        "highest_risk_asset": scored.iloc[0]["asset_id"],
        "highest_p_fail_30d": float(scored.iloc[0]["p_fail_30d"]),
        "schedule": sched,
        "work_order": (wo.model_dump() if hasattr(wo, 'model_dump') else wo.dict()),
    }
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    run_demo()
