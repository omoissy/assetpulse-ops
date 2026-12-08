"""Trained remaining-useful-life (RUL) regressor for the NASA C-MAPSS FD001 turbofan benchmark.

This model is trained and evaluated on turbofan engine data only. It does not score the transformer
telemetry used by ``assetpulse.rul.score_failure_risk``, which remains a heuristic.

Pipeline:
* Training target: RUL = last observed cycle - current cycle per engine, capped at ``RUL_CAP``.
* Features: the 14 FD001 sensors that vary in the data, plus their rolling mean and rolling standard
  deviation over the previous ``WINDOW`` cycles of the same engine, plus the cycle count. Rolling
  windows only look backwards, so a row never sees later cycles.
* Validation: a split by engine id, so no engine appears in both the training and validation sets.
* Test: the model is refit on all 100 training engines and scored on the last cycle of each of the 100
  official test engines against ``RUL_FD001.txt``.
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd

from assetpulse import cmapss

RUL_CAP = 125
WINDOW = 10
RANDOM_STATE = 0
# Settings and sensors s1, s5, s6, s10, s16, s18, s19 are constant (or near constant) in FD001.
FD001_SENSORS = ["s2", "s3", "s4", "s7", "s8", "s9", "s11", "s12", "s13", "s14", "s15", "s17", "s20", "s21"]
MODEL_PARAMS = {"max_iter": 300, "learning_rate": 0.05, "max_leaf_nodes": 15, "min_samples_leaf": 40}


def add_rul_target(df: pd.DataFrame, cap: int | None = RUL_CAP) -> pd.DataFrame:
    out = df.copy()
    last = out.groupby("unit")["cycle"].transform("max")
    rul = (last - out["cycle"]).astype(float)
    out["rul"] = rul.clip(upper=cap) if cap is not None else rul
    return out


def feature_columns(sensors: list[str] = FD001_SENSORS) -> list[str]:
    cols = ["cycle"]
    for s in sensors:
        cols += [s, f"{s}_mean{WINDOW}", f"{s}_std{WINDOW}"]
    return cols


def build_features(df: pd.DataFrame, sensors: list[str] = FD001_SENSORS) -> pd.DataFrame:
    """Add backward-looking rolling features per engine. Rows keep their original order."""
    out = df.sort_values(["unit", "cycle"]).copy()
    grouped = out.groupby("unit", sort=False)[sensors]
    means = grouped.rolling(WINDOW, min_periods=1).mean().reset_index(level=0, drop=True)
    stds = grouped.rolling(WINDOW, min_periods=1).std(ddof=0).reset_index(level=0, drop=True)
    for s in sensors:
        out[f"{s}_mean{WINDOW}"] = means[s]
        out[f"{s}_std{WINDOW}"] = stds[s].fillna(0.0)
    return out.loc[df.index]


def last_cycle_rows(df: pd.DataFrame) -> pd.DataFrame:
    idx = df.groupby("unit")["cycle"].idxmax()
    return df.loc[idx].sort_values("unit")


def engine_split(units: np.ndarray, val_fraction: float = 0.2, seed: int = RANDOM_STATE) -> tuple[set, set]:
    """Split engine ids into disjoint train and validation sets."""
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be between 0 and 1")
    unique = np.unique(units)
    if len(unique) < 2:
        raise ValueError("need at least two engines to split")
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(unique)
    n_val = max(1, round(len(unique) * val_fraction))
    return set(shuffled[n_val:].tolist()), set(shuffled[:n_val].tolist())


def rmse(y_true, y_pred) -> float:
    d = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    return float(np.sqrt(np.mean(d**2)))


def phm08_score(y_true, y_pred) -> float:
    """PHM08 challenge score: late predictions (pred > true) are penalised more than early ones."""
    d = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)))


def make_model(**overrides):
    from sklearn.ensemble import HistGradientBoostingRegressor

    params = {**MODEL_PARAMS, **overrides}
    return HistGradientBoostingRegressor(random_state=RANDOM_STATE, early_stopping=False, **params)


def fit(train_df: pd.DataFrame, **model_overrides):
    feats = build_features(add_rul_target(train_df))
    model = make_model(**model_overrides)
    model.fit(feats[feature_columns()], feats["rul"])
    return model


def predict_last_cycle(model, df: pd.DataFrame) -> pd.DataFrame:
    last = last_cycle_rows(build_features(df))
    pred = np.clip(model.predict(last[feature_columns()]), 0.0, None)
    return pd.DataFrame({"unit": last["unit"].to_numpy(), "pred_rul": pred})


def run_benchmark(data_dir: str | Path, verify: bool = True) -> dict:
    import sklearn

    train, test, true_rul = cmapss.load_fd001(data_dir, verify=verify)

    # 1. Engine-level validation split on the training set only.
    tr_units, val_units = engine_split(train["unit"].to_numpy())
    tr_df = train[train["unit"].isin(tr_units)]
    val_df = train[train["unit"].isin(val_units)]
    model_val = fit(tr_df)
    val_feats = build_features(add_rul_target(val_df))
    val_pred = np.clip(model_val.predict(val_feats[feature_columns()]), 0.0, None)

    # 2. Refit on all training engines, score on the official test set.
    model = fit(train)
    preds = predict_last_cycle(model, test)
    y_pred = preds["pred_rul"].to_numpy()
    y_true = np.asarray(true_rul, dtype=float)
    y_true_capped = np.minimum(y_true, RUL_CAP)

    # Reference point: always predict the mean capped training RUL.
    const = float(add_rul_target(train)["rul"].mean())

    return {
        "dataset": "NASA C-MAPSS FD001 (turbofan engine degradation simulation)",
        "files_sha256": {spec.name: spec.sha256 for spec in cmapss.FD001_FILES.values()},
        "model": "scikit-learn HistGradientBoostingRegressor",
        "model_params": {**MODEL_PARAMS, "random_state": RANDOM_STATE, "early_stopping": False},
        "rul_cap": RUL_CAP,
        "rolling_window": WINDOW,
        "sensors": FD001_SENSORS,
        "n_features": len(feature_columns()),
        "validation": {
            "split": "by engine id, seeded",
            "train_engines": len(tr_units),
            "val_engines": len(val_units),
            "engines_in_both": len(tr_units & val_units),
            "val_rows": len(val_df),
            "rmse_all_cycles_capped_target": round(rmse(val_feats["rul"], val_pred), 3),
        },
        "test": {
            "engines": len(y_true),
            "rmse_vs_RUL_FD001": round(rmse(y_true, y_pred), 3),
            "phm08_score_vs_RUL_FD001": round(phm08_score(y_true, y_pred), 3),
            "rmse_vs_RUL_FD001_capped_at_125": round(rmse(y_true_capped, y_pred), 3),
            "phm08_score_vs_RUL_FD001_capped_at_125": round(phm08_score(y_true_capped, y_pred), 3),
            "constant_mean_baseline_rmse_vs_RUL_FD001": round(rmse(y_true, np.full_like(y_true, const)), 3),
        },
        "environment": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train and evaluate the C-MAPSS FD001 RUL model")
    parser.add_argument("--data", default="data/raw/cmapss", help="directory with verified FD001 files")
    parser.add_argument("--out", default="results/cmapss_fd001_rul.json", help="results JSON path")
    args = parser.parse_args(argv)
    results = run_benchmark(args.data)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results["validation"], indent=2))
    print(json.dumps(results["test"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
