"""Download the official UCI Default of Credit Card Clients dataset (ID 350)."""

from __future__ import annotations

import shutil
import urllib.request
import zipfile
from pathlib import Path

UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"


def download_credit_default(raw_dir: Path | None = None, force: bool = False) -> Path:
    """Download and extract `default of credit card clients.xls` from UCI ML Repository."""
    project_root = Path(__file__).resolve().parents[1]
    target_dir = raw_dir or (project_root / "data" / "raw")
    target_dir.mkdir(parents=True, exist_ok=True)
    target_xls = target_dir / "default of credit card clients.xls"

    if target_xls.exists() and not force:
        print(f"Dataset already exists at {target_xls}")
        return target_xls

    local_parent_copy = project_root.parent / "default of credit card clients.xls"
    if local_parent_copy.exists() and not force:
        shutil.copy2(local_parent_copy, target_xls)
        print(f"Copied local dataset to {target_xls}")
        return target_xls

    zip_path = target_dir / "default_credit.zip"
    tmp_dir = target_dir / "_tmp_extract"
    print(f"Downloading from {UCI_ZIP_URL} ...")
    urllib.request.urlretrieve(UCI_ZIP_URL, zip_path)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(tmp_dir)

    candidates = list(tmp_dir.rglob("*.xls"))
    if not candidates:
        raise FileNotFoundError("No .xls file found inside UCI archive.")

    shutil.copy2(candidates[0], target_xls)
    zip_path.unlink(missing_ok=True)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"Saved dataset to {target_xls} ({target_xls.stat().st_size:,} bytes)")
    return target_xls


if __name__ == "__main__":
    download_credit_default()
