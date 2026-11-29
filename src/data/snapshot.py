"""Dated snapshots of the raw Statistics Canada files.

Statistics Canada revises old numbers, so every download is stored in its own dated folder and
its SHA-256 fingerprint is written to data/manifest.json. Training reads only those files.

python -m src.data.snapshot verify            # check the files in use match the manifest
python -m src.data.snapshot add data/raw/2026-11-06   # register a new dated download
"""

import json
import sys
from pathlib import Path

from src.common import load_config, sha256

MANIFEST = Path("data/manifest.json")


def read_manifest(path=MANIFEST):
    return json.loads(Path(path).read_text()) if Path(path).exists() else []


def add(folder, manifest=MANIFEST):
    folder = Path(folder)
    files = {p.name: sha256(p) for p in sorted(folder.glob("*.csv"))}
    if not files:
        sys.exit(f"No CSV files found in {folder}")
    entry = {"snapshot_date": folder.name, "files": files}
    history = read_manifest(manifest)
    history.append(entry)
    Path(manifest).write_text(json.dumps(history, indent=2))
    return entry


def verify(raw_files, manifest=MANIFEST):
    """Return the files whose content differs from the manifest (empty list = all good)."""
    known = {}
    for entry in read_manifest(manifest):
        known.update(entry["files"])
    return [str(p) for p in raw_files if known.get(Path(p).name) != sha256(p)]


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "verify"
    if cmd == "add":
        print(json.dumps(add(sys.argv[2]), indent=2))
    else:
        bad = verify(load_config()["data"]["raw_files"])
        if bad:
            sys.exit(f"Raw files do not match data/manifest.json: {bad}")
        print("Raw files match the manifest.")
