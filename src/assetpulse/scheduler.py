from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp


def schedule_maintenance(assets: pd.DataFrame, crew_hours_budget: float, spare_units_available: int) -> dict:
    """MILP maintenance scheduler minimizing expected outage SLA + travel cost vs nearest-job heuristic."""
    # Work on positions 0..n-1 so the numpy arrays below line up with rows for any input index.
    assets = assets.reset_index(drop=True)
    n = len(assets)
    # Net savings = avoided SLA failure penalty - (travel_cost + repair_cost)
    net_value = (
        assets["p_fail_30d"] * assets["sla_outage_penalty_usd"]
        - assets["travel_cost_usd"]
        - assets["repair_cost_usd"]
    ).to_numpy(dtype=float)
    hours = assets["crew_hours"].to_numpy(dtype=float)
    spares = assets["spares_needed"].to_numpy(dtype=float)

    res = milp(
        c=-net_value,
        integrality=np.ones(n),
        bounds=Bounds(0, 1),
        constraints=[
            LinearConstraint(hours.reshape(1, -1), -np.inf, crew_hours_budget),
            LinearConstraint(spares.reshape(1, -1), -np.inf, spare_units_available),
        ],
    )
    milp_ids = [assets.iloc[i]["asset_id"] for i in range(n) if res.success and res.x[i] > 0.5]
    milp_savings = float(sum(net_value[i] for i in range(n) if res.success and res.x[i] > 0.5))

    # Baseline: nearest-job greedy heuristic (lowest travel_cost_usd first)
    rem_h, rem_s = crew_hours_budget, spare_units_available
    heur_ids = []
    heur_savings = 0.0
    for idx, row in assets.sort_values("travel_cost_usd").iterrows():
        if row["crew_hours"] <= rem_h and row["spares_needed"] <= rem_s:
            heur_ids.append(row["asset_id"])
            rem_h -= float(row["crew_hours"])
            rem_s -= int(row["spares_needed"])
            heur_savings += float(net_value[idx])

    return {
        "milp_scheduled": milp_ids,
        "milp_net_savings_usd": round(milp_savings, 2),
        "heuristic_scheduled": heur_ids,
        "heuristic_net_savings_usd": round(heur_savings, 2),
        "savings_gain_usd": round(milp_savings - heur_savings, 2),
    }
