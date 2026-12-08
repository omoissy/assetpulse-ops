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

    def test_scheduler_handles_non_default_index(self):
        assets = pd.DataFrame(
            [
                {"asset_id": "A", "p_fail_30d": 0.9, "sla_outage_penalty_usd": 100000, "travel_cost_usd": 900, "repair_cost_usd": 5000, "crew_hours": 6.0, "spares_needed": 1},
                {"asset_id": "B", "p_fail_30d": 0.1, "sla_outage_penalty_usd": 20000, "travel_cost_usd": 100, "repair_cost_usd": 3000, "crew_hours": 6.0, "spares_needed": 1},
                {"asset_id": "C", "p_fail_30d": 0.5, "sla_outage_penalty_usd": 60000, "travel_cost_usd": 400, "repair_cost_usd": 4000, "crew_hours": 6.0, "spares_needed": 1},
            ]
        )
        expected = schedule_maintenance(assets, crew_hours_budget=12.0, spare_units_available=2)
        # Heuristic picks B then C: (0.1*20000-100-3000) + (0.5*60000-400-4000) = 24500.
        self.assertEqual(expected["heuristic_scheduled"], ["B", "C"])
        self.assertEqual(expected["heuristic_net_savings_usd"], 24500.0)

        for index in ([2, 0, 1], [10, 20, 30], ["x", "y", "z"]):
            with self.subTest(index=index):
                got = schedule_maintenance(assets.set_axis(index), crew_hours_budget=12.0, spare_units_available=2)
                self.assertEqual(got, expected)

    def test_workorder_extraction(self):
        wo = parse_field_transcript("Observed oil leak and vibration on TX-103.")
        self.assertEqual(wo.asset_id, "TX-103")
        self.assertEqual(wo.severity, "high")


if __name__ == "__main__":
    unittest.main()
