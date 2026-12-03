"""Fetch newly published months from Statistics Canada automatically (no manual download).

Statistics Canada publishes every table as one "full table" ZIP file, which is updated on each
release. This module downloads that ZIP, keeps only the 72 series this project uses (same basis
and seasonal adjustment as configs/config.yaml) for the most recent months, rewrites them in the
same "as displayed" layout as a manual download, and adds them with the SAME update step as the
web page (src/data/update.py): validation first, nothing changes if anything is wrong, and the
added file is kept and hashed in data/manifest.json.

python -m src.data.fetch                       # download and add new months
python -m src.data.fetch --dry-run             # download and show what would change, change nothing
python -m src.data.fetch --source table.zip    # use an already downloaded ZIP instead
"""

import calendar
import csv
import io
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from src.common import load_config
from src.data.update import UpdateError, add_update, merge_and_check, read_new_rows

TABLE_ID = "12100163"
URL = f"https://www150.statcan.gc.ca/n1/en/tbl/csv/{TABLE_ID}-eng.zip"
RECENT_MONTHS = 36  # new months plus the annual revision of earlier years
FLOWS = ("Import", "Export")


class FetchError(RuntimeError):
    """The download or the file did not look as expected; the current data is unchanged."""


def download(url=URL, attempts=3, wait_s=30):
    """Download the full-table ZIP to a temporary file and return its path."""
    last_error = None
    for attempt in range(1, attempts + 1):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "trade-forecast"})
            with urllib.request.urlopen(request, timeout=300) as response:
                fd, path = tempfile.mkstemp(suffix=".zip")
                with open(fd, "wb") as out:
                    while chunk := response.read(1 << 20):
                        out.write(chunk)
            return Path(path)
        except OSError as err:  # network errors, timeouts, HTTP errors
            last_error = err
            if attempt < attempts:
                time.sleep(wait_s)
    raise FetchError(f"Could not download {url} after {attempts} attempts: {last_error}")


def strip_code(labels):
    """'Crude oil and crude bitumen [C121]' -> 'Crude oil and crude bitumen'.

    The full-table file adds the classification code to each label; the manual 'as displayed'
    download (and so the series names in configs/series.yaml) does not."""
    return labels.str.replace(r"\s*\[[^\]]*\]\s*$", "", regex=True).str.strip()


def _find_column(columns, name=None, prefix=None):
    for c in columns:
        if (name and c.strip().lower() == name.lower()) or (prefix and c.startswith(prefix)):
            return c
    wanted = name or f"{prefix}..."
    raise FetchError(f"Column '{wanted}' not found in the Statistics Canada file: {list(columns)}")


def read_full_table(zip_path, cfg, recent_months=RECENT_MONTHS):
    """Rows for our series from the full-table ZIP: date, product, flow, value_millions."""
    try:
        archive = zipfile.ZipFile(zip_path)
    except zipfile.BadZipFile as err:
        raise FetchError(f"{zip_path} is not a ZIP file") from err
    with archive:
        names = [n for n in archive.namelist() if n.endswith(".csv") and "MetaData" not in n]
        if not names:
            raise FetchError("No data CSV inside the ZIP file")
        with archive.open(names[0]) as f:
            columns = pd.read_csv(f, nrows=0, encoding="utf-8-sig").columns
        col = {
            "date": _find_column(columns, name="REF_DATE"),
            "flow": _find_column(columns, name="Trade"),
            "basis": _find_column(columns, name="Basis"),
            "adjustment": _find_column(columns, name="Seasonal adjustment"),
            "product": _find_column(columns, prefix="North American Product Classification"),
            "scale": _find_column(columns, name="SCALAR_FACTOR"),
            "value": _find_column(columns, name="VALUE"),
        }
        parts, seen = [], {"flow": set(), "basis": set(), "adjustment": set()}
        with archive.open(names[0]) as f:
            for chunk in pd.read_csv(
                f, usecols=list(col.values()), dtype=str, chunksize=200_000, encoding="utf-8-sig"
            ):
                chunk = chunk.rename(columns={v: k for k, v in col.items()})
                for c in ("flow", "basis", "adjustment", "product"):
                    chunk[c] = strip_code(chunk[c])
                for c in seen:
                    seen[c].update(chunk[c].dropna().unique())
                keep = (
                    chunk["flow"].isin(FLOWS)
                    & (chunk["basis"] == cfg["data"]["basis"])
                    & (chunk["adjustment"] == cfg["data"]["adjustment"])
                )
                parts.append(chunk[keep])
    rows = pd.concat(parts, ignore_index=True)
    if rows.empty:
        raise FetchError(
            f"No rows for flows {list(FLOWS)}, basis '{cfg['data']['basis']}' and adjustment "
            f"'{cfg['data']['adjustment']}'. The file has flows {sorted(seen['flow'])}, "
            f"bases {sorted(seen['basis'])} and adjustments {sorted(seen['adjustment'])}"
        )
    rows["series_id"] = rows["product"] + " | " + rows["flow"]
    rows = rows[rows["series_id"].isin(cfg["series"])]
    missing = sorted(set(cfg["series"]) - set(rows["series_id"]))
    if missing:
        raise FetchError(f"{len(missing)} of our series are not in the file, e.g. {missing[:3]}")
    # a group with a single child appears twice under the same name (same values): keep one
    rows = rows.drop_duplicates(["date", "series_id"], keep="last")
    scales = set(rows["scale"].str.strip().str.lower())
    if scales != {"millions"}:
        raise FetchError(f"Expected values in millions, found scale {sorted(scales)}")
    rows["date"] = pd.to_datetime(rows["date"], format="%Y-%m")
    rows["value_millions"] = pd.to_numeric(rows["value"], errors="coerce")
    first = rows["date"].max() - pd.DateOffset(months=recent_months - 1)
    rows = rows[rows["date"] >= first]
    return rows[["date", "product", "flow", "value_millions"]].reset_index(drop=True)


def to_as_displayed(rows, cfg):
    """Write rows in the same layout as a manual 'as displayed' download (bytes of a CSV)."""
    months = sorted(rows["date"].unique())
    products = sorted(rows["product"].unique())
    labels = [f"{calendar.month_name[m.month]} {m.year}" for m in pd.to_datetime(months)]
    wide = rows.pivot_table(
        index=["flow", "product"], columns="date", values="value_millions", aggfunc="last"
    )
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow([f"Table: {TABLE_ID[:2]}-{TABLE_ID[2:4]}-{TABLE_ID[4:]}-01 (fetched automatically)"])
    product_row = ["", "", "North American Product Classification System (NAPCS 2017)"]
    for p in products:
        product_row += [p] + [""] * (len(months) - 1)
    w.writerow(product_row)
    w.writerow(["Trade", "Basis", "Seasonal adjustment"] + labels * len(products))
    w.writerow(["", "", ""] + ["Dollars"] * (len(months) * len(products)))
    for flow in FLOWS:
        line = [flow, cfg["data"]["basis"], cfg["data"]["adjustment"]]
        for p in products:
            for m in months:
                v = wide.at[(flow, p), m] if (flow, p) in wide.index else float("nan")
                line.append(".." if pd.isna(v) else repr(float(v)))
        w.writerow(line)
    return out.getvalue().encode("utf-8")


def run(source=None, dry_run=False, cfg=None):
    cfg = cfg or load_config()
    zip_path = Path(source) if source else download()
    try:
        content = to_as_displayed(read_full_table(zip_path, cfg), cfg)
    finally:
        if not source:
            zip_path.unlink(missing_ok=True)
    if dry_run:
        with tempfile.TemporaryDirectory() as tmp:
            candidate = Path(tmp) / "fetched.csv"
            candidate.write_bytes(content)
            new = read_new_rows(candidate, cfg)
        current = pd.read_csv(cfg["data"]["processed_file"], parse_dates=["date"])
        _, summary = merge_and_check(current, new, cfg)
        summary["file"] = None
        summary["dry_run"] = True
        return summary
    return add_update(content, cfg, source="fetched automatically from the full-table ZIP")


def main(argv):
    source = argv[argv.index("--source") + 1] if "--source" in argv else None
    try:
        summary = run(source=source, dry_run="--dry-run" in argv)
    except (FetchError, UpdateError) as err:
        sys.exit(f"Fetch stopped, data unchanged: {err}")
    if summary["months_added"] == 0 and summary["values_revised"] == 0:
        print(f"No new data: the latest month is still {summary['new_last_month']}.")
    else:
        prefix = "Would add" if summary.get("dry_run") else "Added"
        print(
            f"{prefix} {summary['months_added']} month(s) up to {summary['new_last_month']} "
            f"and {summary['values_revised']} revised value(s)."
        )


if __name__ == "__main__":
    main(sys.argv[1:])
