"""Download, verify and load the two datasets.

Run `python -m src.data` once to fetch everything into data/raw/.
"""
from __future__ import annotations

import hashlib
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from src.config import DATA_RAW, DATASETS


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(name: str) -> Path:
    """Download dataset `name` into data/raw/<name>/ if missing, then verify its hash."""
    spec = DATASETS[name]
    target_dir = DATA_RAW / name
    target_dir.mkdir(parents=True, exist_ok=True)
    path = target_dir / spec["filename"]
    if not path.exists():
        req = urllib.request.Request(spec["url"], headers={"User-Agent": "python-urllib (course-project)"})
        with urllib.request.urlopen(req, timeout=120) as resp, open(path, "wb") as out:
            out.write(resp.read())
    digest = sha256_of(path)
    if spec["sha256"] is not None and digest != spec["sha256"]:
        raise RuntimeError(f"{name}: sha256 mismatch ({digest} != {spec['sha256']}); source file changed")
    return path


def _safe_extract(zip_path: Path, dest: Path) -> None:
    """Extract a zip, refusing any member that would land outside `dest`."""
    dest = dest.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.namelist():
            out = (dest / member).resolve()
            if dest not in out.parents and out != dest:
                raise RuntimeError(f"unsafe path in archive: {member}")
        zf.extractall(dest)


def load_support2() -> pd.DataFrame:
    """SUPPORT2: 9,105 critically ill patients, 42 features + outcome columns."""
    return pd.read_csv(fetch("support2"))


def load_superconductivity() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Superconductivity: returns (features+critical_temp, element composition + material formula).

    The two files are row-aligned in the original release.
    """
    zip_path = fetch("superconductivity")
    out_dir = zip_path.parent / "extracted"
    if not (out_dir / "train.csv").exists():
        out_dir.mkdir(exist_ok=True)
        _safe_extract(zip_path, out_dir)
    train = pd.read_csv(out_dir / "train.csv")
    unique_m = pd.read_csv(out_dir / "unique_m.csv")
    return train, unique_m


if __name__ == "__main__":
    for name in DATASETS:
        p = fetch(name)
        print(f"{name:18s} {p.stat().st_size/1024:8.1f} KB  sha256={sha256_of(p)}")
    s2 = load_support2()
    sc, um = load_superconductivity()
    print("support2          ", s2.shape)
    print("superconductivity ", sc.shape, " unique_m", um.shape)
