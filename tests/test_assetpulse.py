import unittest

import pandas as pd

from assetpulse.rul import score_failure_risk
from assetpulse.scheduler import schedule_maintenance
from assetpulse.workorder import parse_field_transcript


class TestAssetPulse(unittest.TestCase):
    def test_rul_and_milp_beats_nearest_heuristic(self):
        telemetry = pd.DataFrame(
            [
                {"asset_id": "TX-101", "oil_temp_c": 95.0, "h2_ppm": 420, "age_years": 27, "crew_hours": 8.0, "spares_needed": 1, "travel_cost_usd": 1200, "repair_cost_usd": 8000, "sla_outage_penalty_usd": 200000},
                {"asset_id": "TX-102", "oil_temp_c": 60.0, "h2_ppm": 25, "age_years": 8, "crew_hours": 8.0, "spares_needed": 1, "travel_cost_usd": 200, "repair_cost_usd": 4000, "sla_outage_penalty_usd": 20000},
            ]
        )
        scored = score_failure_risk(telemetry)
        self.assertEqual(scored.iloc[0]["asset_id"], "TX-101")
        sched = schedule_maintenance(scored, crew_hours_budget=10.0, spare_units_available=1)
        self.assertEqual(sched["milp_scheduled"], ["TX-101"])
        self.assertGreater(sched["milp_net_savings_usd"], sched["heuristic_net_savings_usd"])

    def test_workorder_extraction(self):
        wo = parse_field_transcript("Observed oil leak and vibration on TX-103.")
        self.assertEqual(wo.asset_id, "TX-103")
        self.assertEqual(wo.severity, "high")


if __name__ == "__main__":
    unittest.main()
