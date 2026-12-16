"""Download and unpack the UCI SECOM dataset.

Usage:
    python data/download_data.py

Source: https://doi.org/10.24432/C54305
"""

from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path


URL = "https://archive.ics.uci.edu/static/public/179/secom.zip"
RAW_DIR = Path(__file__).resolve().parent / "raw"


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    target = RAW_DIR / "secom.zip"
    if not target.exists():
        print(f"Downloading {URL}")
        with urllib.request.urlopen(URL, timeout=120) as response:
            target.write_bytes(response.read())
    print(f"Unpacking into {RAW_DIR}")
    with zipfile.ZipFile(target) as archive:
        archive.extractall(RAW_DIR)
    for name in ["secom.data", "secom_labels.data", "secom.names"]:
        path = RAW_DIR / name
        print(f"  {name}: {path.stat().st_size if path.exists() else 'MISSING'}")


if __name__ == "__main__":
    main()
