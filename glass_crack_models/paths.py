"""Filesystem locations. Everything is resolved from DATA_ROOT and OUT_ROOT so the same
code runs on the laptop, Colab and the cluster with only environment variables changed."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def data_root() -> Path:
    return Path(os.environ.get("DATA_ROOT", REPO_ROOT / "temp" / "glass_crack_dataset_bundle")).resolve()


def out_root() -> Path:
    return Path(os.environ.get("OUT_ROOT", REPO_ROOT / "outputs")).resolve()


def labels_version() -> str:
    """GLASS_LABELS selects a corrected copy of the glass core (plan V5, E8 audit: GLASS_LABELS=v2); empty = original."""
    return os.environ.get("GLASS_LABELS", "")


def merged_dir(version: str | None = None) -> Path:
    v = labels_version() if version is None else version
    return data_root() / "processed" / ("glass_merged_seg" + (f"_{v}" if v else ""))


def linear_dir(version: str | None = None) -> Path:
    v = labels_version() if version is None else version
    return data_root() / "processed" / ("glass_merged_linear" + (f"_{v}" if v else ""))


def agdd_dir() -> Path:
    return data_root() / "datasets" / "agdd_aircraft_glass" / "data"


def cubit_dir() -> Path:
    return data_root() / "datasets" / "cubit_inseg"


def results_csv() -> Path:
    return out_root() / "results" / "results.csv"


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve(path: str | Path) -> Path:
    """Expand ${DATA_ROOT}/${OUT_ROOT} placeholders used in config files."""
    s = str(path).replace("${DATA_ROOT}", str(data_root())).replace("${OUT_ROOT}", str(out_root()))
    return Path(os.path.expandvars(s)).expanduser()
