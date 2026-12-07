from __future__ import annotations

import numpy as np
import pandas as pd


def score_failure_risk(telemetry: pd.DataFrame) -> pd.DataFrame:
    """Compute 30-day failure probability and estimated RUL from sensor z-scores vs time-based age."""
    df = telemetry.copy()
    z_temp = (df["oil_temp_c"] - df["oil_temp_c"].mean()) / max(df["oil_temp_c"].std(ddof=0), 1e-6)
    z_gas = (df["h2_ppm"] - df["h2_ppm"].mean()) / max(df["h2_ppm"].std(ddof=0), 1e-6)
    logit = -1.5 + 1.1 * z_temp + 1.4 * z_gas + 0.03 * (df["age_years"] - 15.0)
    df["p_fail_30d"] = np.round(1.0 / (1.0 + np.exp(-logit)), 4)
    df["est_rul_days"] = np.round(np.clip(180.0 * (1.0 - df["p_fail_30d"]), 5.0, 180.0), 1)
    return df.sort_values("p_fail_30d", ascending=False).reset_index(drop=True)
