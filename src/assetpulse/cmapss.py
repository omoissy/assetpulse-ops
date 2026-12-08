"""NASA C-MAPSS FD001 turbofan data: pinned download, checksum verification, loading and validation.

The files are fetched from public GitHub mirrors pinned to a commit and are accepted only if their
SHA-256 matches the value recorded here and their shape matches the published FD001 layout. Nothing
in a downloaded file is ever executed; files are parsed as whitespace-separated numbers only.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

INDEX_COLUMNS = ["unit", "cycle"]
SETTING_COLUMNS = ["setting_1", "setting_2", "setting_3"]
SENSOR_COLUMNS = [f"s{i}" for i in range(1, 22)]
COLUMNS = INDEX_COLUMNS + SETTING_COLUMNS + SENSOR_COLUMNS  # 26 columns

MAX_DOWNLOAD_BYTES = 10 * 1024 * 1024  # each FD001 file is under 4 MB

_MIRROR = "https://raw.githubusercontent.com/edwardzjl/CMAPSSData/ed40e40e38f95fcfb84a8f48972a3f22a46fbb1d"


@dataclass(frozen=True)
class FileSpec:
    name: str
    url: str
    sha256: str
    rows: int
    cols: int
    units: int | None  # distinct engine ids expected, None for the RUL file


FD001_FILES: dict[str, FileSpec] = {
    "train": FileSpec(
        "train_FD001.txt",
        f"{_MIRROR}/train_FD001.txt",
        "963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8",
        20631,
        26,
        100,
    ),
    "test": FileSpec(
        "test_FD001.txt",
        f"{_MIRROR}/test_FD001.txt",
        "3cda7109ce17bafb5443f2ac926cfcf88154b941b8c4cf95eb55d1ddd6f52851",
        13096,
        26,
        100,
    ),
    "rul": FileSpec(
        "RUL_FD001.txt",
        f"{_MIRROR}/RUL_FD001.txt",
        "a19c8ec94931949d0485bdc35118206e9c81c4547b422efb9cf86f4ceddbceca",
        100,
        1,
        None,
    ),
}


class DataIntegrityError(ValueError):
    """Raised when a data file fails checksum or shape validation."""


def sha256_file(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_checksum(path: str | os.PathLike, expected_sha256: str) -> None:
    actual = sha256_file(path)
    if actual != expected_sha256.lower():
        raise DataIntegrityError(f"SHA-256 mismatch for {path}: expected {expected_sha256}, got {actual}")


def _parse_numeric(path: str | os.PathLike, spec: FileSpec) -> np.ndarray:
    try:
        arr = np.loadtxt(path, dtype=float, ndmin=2)
    except ValueError as exc:
        raise DataIntegrityError(f"{path} is not a whitespace-separated numeric table: {exc}") from exc
    if arr.shape != (spec.rows, spec.cols):
        raise DataIntegrityError(f"{path} has shape {arr.shape}, expected {(spec.rows, spec.cols)}")
    if not np.isfinite(arr).all():
        raise DataIntegrityError(f"{path} contains non-finite values")
    return arr


def validate_table(arr: np.ndarray, spec: FileSpec, path: str | os.PathLike = "<array>") -> None:
    if arr.shape != (spec.rows, spec.cols):
        raise DataIntegrityError(f"{path} has shape {arr.shape}, expected {(spec.rows, spec.cols)}")
    if spec.units is not None:
        units = np.unique(arr[:, 0])
        if len(units) != spec.units:
            raise DataIntegrityError(f"{path} has {len(units)} engines, expected {spec.units}")
        # cycles must start at 1 and increase by 1 within each engine
        frame = pd.DataFrame(arr[:, :2], columns=INDEX_COLUMNS)
        for _, grp in frame.groupby("unit", sort=False):
            cycles = grp["cycle"].to_numpy()
            if cycles[0] != 1 or not np.all(np.diff(cycles) == 1):
                raise DataIntegrityError(f"{path} has non-contiguous cycles for an engine")
    elif (arr < 0).any():
        raise DataIntegrityError(f"{path} contains negative RUL values")


def load_file(path: str | os.PathLike, spec: FileSpec, verify: bool = True) -> np.ndarray:
    """Verify checksum (by default), parse and validate one FD001 file."""
    if verify:
        verify_checksum(path, spec.sha256)
    arr = _parse_numeric(path, spec)
    validate_table(arr, spec, path)
    return arr


def to_frame(arr: np.ndarray) -> pd.DataFrame:
    df = pd.DataFrame(arr, columns=COLUMNS)
    df[INDEX_COLUMNS] = df[INDEX_COLUMNS].astype(int)
    return df


def load_fd001(data_dir: str | os.PathLike, verify: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Return (train, test, true_rul) for FD001 from ``data_dir`` after verification."""
    data_dir = Path(data_dir)
    train = to_frame(load_file(data_dir / FD001_FILES["train"].name, FD001_FILES["train"], verify))
    test = to_frame(load_file(data_dir / FD001_FILES["test"].name, FD001_FILES["test"], verify))
    rul = load_file(data_dir / FD001_FILES["rul"].name, FD001_FILES["rul"], verify)[:, 0]
    return train, test, rul


def download_fd001(dest: str | os.PathLike, timeout: float = 60.0) -> list[Path]:
    """Download the three FD001 files into ``dest``, keeping each only if its SHA-256 matches."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    saved = []
    for spec in FD001_FILES.values():
        target = dest / spec.name
        if target.exists():
            verify_checksum(target, spec.sha256)
            saved.append(target)
            continue
        if not spec.url.startswith("https://"):
            raise DataIntegrityError(f"refusing non-HTTPS URL {spec.url}")
        fd, tmp_name = tempfile.mkstemp(dir=dest, prefix=".download-", suffix=".part")
        try:
            with os.fdopen(fd, "wb") as out, urllib.request.urlopen(spec.url, timeout=timeout) as resp:
                total = 0
                while chunk := resp.read(1 << 16):
                    total += len(chunk)
                    if total > MAX_DOWNLOAD_BYTES:
                        raise DataIntegrityError(f"{spec.url} exceeds {MAX_DOWNLOAD_BYTES} bytes")
                    out.write(chunk)
            verify_checksum(tmp_name, spec.sha256)
            shutil.move(tmp_name, target)
        finally:
            if os.path.exists(tmp_name):
                os.remove(tmp_name)
        saved.append(target)
    return saved


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download and verify NASA C-MAPSS FD001")
    parser.add_argument("--dest", default="data/raw/cmapss", help="directory for the downloaded files")
    args = parser.parse_args(argv)
    for path in download_fd001(args.dest):
        print(f"verified {path} sha256={sha256_file(path)}")
    load_fd001(args.dest)
    print("shape checks passed: train 20631x26, test 13096x26, RUL 100 values, 100 engines each")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
