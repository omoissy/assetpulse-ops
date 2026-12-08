import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from assetpulse import cmapss
from assetpulse import rul_model as rm

REPO = Path(__file__).resolve().parents[1]


def synthetic_fleet(n_units=6, seed=0):
    """Small synthetic run-to-failure fleet in the C-MAPSS column layout (test fixture only)."""
    rng = np.random.default_rng(seed)
    rows = []
    for unit in range(1, n_units + 1):
        life = int(rng.integers(40, 70))
        for cycle in range(1, life + 1):
            wear = cycle / life
            row = {"unit": unit, "cycle": cycle, "setting_1": 0.0, "setting_2": 0.0, "setting_3": 100.0}
            for i in range(1, 22):
                row[f"s{i}"] = 100.0 + i + 5.0 * wear**2 * (1 if i % 2 else -1) + rng.normal(0, 0.05)
            rows.append(row)
    return pd.DataFrame(rows, columns=cmapss.COLUMNS)


def write_table(path, arr):
    np.savetxt(path, arr, fmt="%.4f")
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------- checksum and shape validation ----------

def test_checksum_accepts_match_and_rejects_tampered_file(tmp_path):
    f = tmp_path / "x.txt"
    f.write_text("1 2 3\n")
    good = hashlib.sha256(b"1 2 3\n").hexdigest()
    cmapss.verify_checksum(f, good)
    f.write_text("1 2 4\n")
    with pytest.raises(cmapss.DataIntegrityError):
        cmapss.verify_checksum(f, good)


def test_load_file_rejects_bad_checksum_before_parsing(tmp_path):
    spec = cmapss.FD001_FILES["rul"]
    f = tmp_path / spec.name
    f.write_text("\n".join(["50"] * 100) + "\n")
    with pytest.raises(cmapss.DataIntegrityError, match="SHA-256"):
        cmapss.load_file(f, spec)


def test_shape_and_structure_validation(tmp_path):
    fleet = synthetic_fleet(n_units=2)
    arr = fleet.to_numpy(dtype=float)
    f = tmp_path / "t.txt"
    spec = cmapss.FileSpec("t.txt", "https://example.invalid", write_table(f, arr), len(arr), 26, 2)
    assert cmapss.load_file(f, spec).shape == (len(arr), 26)

    wrong_cols = cmapss.FileSpec("t.txt", "", spec.sha256, len(arr), 25, 2)
    with pytest.raises(cmapss.DataIntegrityError, match="shape"):
        cmapss.load_file(f, wrong_cols)

    gap = arr.copy()
    gap[3, 1] += 1  # break cycle contiguity in engine 1
    with pytest.raises(cmapss.DataIntegrityError, match="non-contiguous"):
        cmapss.validate_table(gap, spec)

    bad = tmp_path / "bad.txt"
    bad.write_text("1 2 abc\n")
    with pytest.raises(cmapss.DataIntegrityError, match="numeric"):
        cmapss.load_file(bad, cmapss.FileSpec("bad.txt", "", "", 1, 3, None), verify=False)


def test_published_fd001_specs():
    s = cmapss.FD001_FILES
    assert (s["train"].rows, s["train"].cols, s["train"].units) == (20631, 26, 100)
    assert (s["test"].rows, s["test"].cols, s["test"].units) == (13096, 26, 100)
    assert (s["rul"].rows, s["rul"].cols) == (100, 1)
    assert all(spec.url.startswith("https://raw.githubusercontent.com/") for spec in s.values())


class _FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def test_download_keeps_only_checksum_verified_files(tmp_path, monkeypatch):
    payload = b"1 2 3\n"
    good = cmapss.FileSpec("a.txt", "https://example.invalid/a.txt", hashlib.sha256(payload).hexdigest(), 1, 3, None)
    monkeypatch.setattr(cmapss, "FD001_FILES", {"a": good})
    monkeypatch.setattr(cmapss.urllib.request, "urlopen", lambda url, timeout: _FakeResponse(payload))
    assert cmapss.download_fd001(tmp_path / "ok") == [tmp_path / "ok" / "a.txt"]

    bad = cmapss.FileSpec("a.txt", good.url, "0" * 64, 1, 3, None)
    monkeypatch.setattr(cmapss, "FD001_FILES", {"a": bad})
    with pytest.raises(cmapss.DataIntegrityError):
        cmapss.download_fd001(tmp_path / "bad")
    assert os.listdir(tmp_path / "bad") == []  # rejected download leaves nothing behind


def test_download_refuses_plain_http(tmp_path, monkeypatch):
    spec = cmapss.FileSpec("a.txt", "http://example.invalid/a.txt", "0" * 64, 1, 3, None)
    monkeypatch.setattr(cmapss, "FD001_FILES", {"a": spec})
    with pytest.raises(cmapss.DataIntegrityError, match="HTTPS"):
        cmapss.download_fd001(tmp_path)


# ---------- targets, features, split, metrics ----------

def test_rul_target_is_capped_and_counts_down():
    df = synthetic_fleet(n_units=1)
    life = df["cycle"].max()
    out = rm.add_rul_target(df, cap=30)
    assert out["rul"].iloc[-1] == 0
    assert out["rul"].max() == 30
    assert rm.add_rul_target(df, cap=None)["rul"].iloc[0] == life - 1


def test_rolling_features_never_look_ahead():
    df = synthetic_fleet(n_units=2)
    base = rm.build_features(df)
    changed = df.copy()
    last_idx = changed[changed["unit"] == 1].index[-1]
    changed.loc[last_idx, rm.FD001_SENSORS] += 1000.0
    after = rm.build_features(changed)
    earlier = df.index[(df["unit"] == 1) & (df.index < last_idx)]
    cols = rm.feature_columns()
    pd.testing.assert_frame_equal(base.loc[earlier, cols], after.loc[earlier, cols])
    assert list(base.index) == list(df.index)
    assert not base[cols].isna().any().any()


def test_engine_split_is_disjoint_complete_and_seeded():
    units = np.repeat(np.arange(1, 101), 3)
    tr, val = rm.engine_split(units, 0.2, seed=0)
    assert tr.isdisjoint(val)
    assert tr | val == set(range(1, 101))
    assert len(val) == 20
    assert rm.engine_split(units, 0.2, seed=0) == (tr, val)
    with pytest.raises(ValueError):
        rm.engine_split(units, 1.5)


def test_metrics():
    assert rm.rmse([0, 0], [3, 4]) == pytest.approx(np.sqrt(12.5))
    assert rm.phm08_score([10], [10]) == 0.0
    assert rm.phm08_score([23], [10]) == pytest.approx(np.e - 1)  # early by 13
    assert rm.phm08_score([0], [10]) == pytest.approx(np.e - 1)  # late by 10
    assert rm.phm08_score([0], [10]) > rm.phm08_score([20], [10])  # late costs more than early


def test_model_trains_on_synthetic_fixture():
    fleet = synthetic_fleet(n_units=8)
    tr, val = rm.engine_split(fleet["unit"].to_numpy(), 0.25)
    model = rm.fit(fleet[fleet["unit"].isin(tr)], max_iter=50)
    test = fleet[fleet["unit"].isin(val)]
    # truncate validation engines like the official test set
    test = test[test["cycle"] <= test.groupby("unit")["cycle"].transform("max") - 10]
    preds = rm.predict_last_cycle(model, test)
    assert sorted(preds["unit"]) == sorted(val)
    assert (preds["pred_rul"] >= 0).all()
    early = rm.predict_last_cycle(model, test[test["cycle"] <= 5])
    assert early["pred_rul"].mean() > preds["pred_rul"].mean()


# ---------- committed results ----------

def test_committed_results_come_from_the_verified_files():
    results = json.loads((REPO / "results" / "cmapss_fd001_rul.json").read_text())
    assert results["files_sha256"] == {s.name: s.sha256 for s in cmapss.FD001_FILES.values()}
    assert results["validation"]["engines_in_both"] == 0
    assert results["test"]["engines"] == 100
    assert results["rul_cap"] == rm.RUL_CAP


@pytest.mark.skipif(
    not (Path(os.environ.get("CMAPSS_DIR", REPO / "data/raw/cmapss")) / "train_FD001.txt").exists(),
    reason="C-MAPSS FD001 not downloaded (run: make cmapss-download)",
)
def test_benchmark_reproduces_committed_results():
    pytest.importorskip("sklearn")
    data = Path(os.environ.get("CMAPSS_DIR", REPO / "data/raw/cmapss"))
    committed = json.loads((REPO / "results" / "cmapss_fd001_rul.json").read_text())
    fresh = rm.run_benchmark(data)
    for key, value in committed["test"].items():
        assert fresh["test"][key] == pytest.approx(value, rel=0.02), key
