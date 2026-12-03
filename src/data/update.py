"""Add newly published months to the data from a downloaded Statistics Canada file.

The full table is too large to download in one go, so each month you download only the latest
months (same "as displayed" CSV format as the two original files) and add it here. The new file
is checked BEFORE it is used: if anything is wrong the current data is left untouched.

Steps: read the file -> merge into the current data (new values win) -> run the validation
checks on the merged data -> only then replace data/processed/trade.csv (atomically), keep the
raw file in data/raw/updates/ and record its SHA-256 in data/manifest.json.

Used by the web page (POST /data/update). `python -m src.data.clean` reads the same update
files, so re-cleaning from scratch gives the same result.
"""

import datetime
import json
import os
import tempfile
import threading
from pathlib import Path

import pandas as pd

from src.common import load_config, sha256
from src.data.clean import UPDATES, read_wide_file
from src.data.validate import has_errors, validate

MAX_BYTES = 50 * 1024 * 1024
MANIFEST = Path("data/manifest.json")
_lock = threading.Lock()


class UpdateError(ValueError):
    """The uploaded file was rejected; the message says why and the current data is unchanged."""


def read_new_rows(path, cfg):
    """Parse the uploaded file into tidy rows for the series we use."""
    try:
        tidy = read_wide_file(path, cfg["data"]["basis"], cfg["data"]["adjustment"])
    except (SystemExit, StopIteration, ValueError, KeyError, IndexError, UnicodeDecodeError) as err:
        raise UpdateError(
            "This does not look like a Statistics Canada 'as displayed' CSV for table "
            "12-10-0163-01 (same layout as your two original files, with the basis and "
            "seasonal adjustment from configs/config.yaml)."
        ) from err
    tidy["series_id"] = tidy["product"] + " | " + tidy["flow"]
    tidy = tidy[tidy["series_id"].isin(cfg["series"])][["date", "series_id", "value"]]
    if tidy.empty:
        raise UpdateError("The file contains none of the 72 series this project uses.")
    return tidy


def merge_and_check(current, new, cfg):
    """Return (merged data, summary). Raises UpdateError if the merged data fails validation."""
    old_last = current["date"].max()
    key = ["series_id", "date"]
    both = current.merge(new, on=key, suffixes=("_old", "_new"))
    revised = int(((both["value_old"] - both["value_new"]).abs() > 1).sum())
    merged = pd.concat([current[["date", "series_id", "value"]], new], ignore_index=True)
    merged = merged.drop_duplicates(key, keep="last").sort_values(key).reset_index(drop=True)
    results = validate(merged, cfg["series"], cfg["schema"])
    if has_errors(results):
        reasons = "; ".join(
            f"{r['check']}: {r['message']}" for r in results if r["status"] == "ERROR"
        )
        raise UpdateError(f"The data would fail validation, so nothing was changed. {reasons}")
    new_last = merged["date"].max()
    summary = {
        "previous_last_month": old_last.strftime("%Y-%m"),
        "new_last_month": new_last.strftime("%Y-%m"),
        "months_added": int((new_last.year - old_last.year) * 12 + new_last.month - old_last.month),
        "rows_added": int(len(merged) - len(current)),
        "values_revised": revised,
    }
    return merged, summary


def add_update(content, cfg=None, source="added from the web page"):
    """Check an uploaded file and, only if it is good, add it to the data."""
    cfg = cfg or load_config()
    if not content:
        raise UpdateError("The file is empty.")
    if len(content) > MAX_BYTES:
        raise UpdateError("The file is larger than 50 MB.")
    processed = Path(cfg["data"]["processed_file"])
    if not processed.exists():
        raise UpdateError("There is no current data yet: run `python -m src.data.clean` first.")
    with _lock, tempfile.TemporaryDirectory() as tmp:
        candidate = Path(tmp) / "upload.csv"
        candidate.write_bytes(content)
        new = read_new_rows(candidate, cfg)
        current = pd.read_csv(processed, parse_dates=["date"])
        merged, summary = merge_and_check(current, new, cfg)
        if summary["months_added"] == 0 and summary["values_revised"] == 0:
            summary["file"] = None  # nothing new: do not keep a copy
            return summary

        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        UPDATES.mkdir(parents=True, exist_ok=True)
        saved = UPDATES / f"update-{stamp}.csv"
        saved.write_bytes(content)
        fd, tmp_out = tempfile.mkstemp(dir=processed.parent, suffix=".csv")
        os.close(fd)
        merged.assign(status="").to_csv(tmp_out, index=False)
        os.replace(tmp_out, processed)  # atomic: readers see the old file or the new one

        history = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else []
        history.append(
            {
                "snapshot_date": datetime.date.today().isoformat(),
                "source": f"Statistics Canada Table 12-10-0163-01, {source}",
                "files": {saved.name: sha256(saved)},
            }
        )
        MANIFEST.write_text(json.dumps(history, indent=2))
    summary["file"] = saved.name
    return summary
