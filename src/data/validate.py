"""make validate: schema, domain and statistical checks. Hard errors stop the pipeline."""

import sys

import numpy as np
import pandas as pd


def check(name, ok, message, severity="ERROR"):
    return {"check": name, "status": "PASS" if ok else severity, "message": "" if ok else message}


def validate(df, series, schema, min_months=None):
    min_months = min_months or schema["min_months"]
    out = []
    # 1. Schema: columns and types
    missing = [c for c in schema["required_columns"] if c not in df.columns]
    out.append(check("required_columns", not missing, f"Missing columns: {missing}"))
    if missing:
        return out
    numeric = pd.api.types.is_numeric_dtype(df["value"])
    dated = pd.api.types.is_datetime64_any_dtype(df["date"])
    out.append(check("value_is_numeric", numeric, "value column is not numeric"))
    out.append(check("date_is_date", dated, "date column is not a date"))
    if not (numeric and dated):
        return out
    # 2. Domain rules
    out.append(
        check(
            "no_empty_values",
            df["value"].notna().all(),
            f"{int(df['value'].isna().sum())} empty values",
        )
    )
    out.append(
        check(
            "positive_values",
            bool((df["value"].dropna() > 0).all()),
            "Zero or negative trade values found",
        )
    )
    dups = int(df.duplicated(["series_id", "date"]).sum())
    out.append(check("no_duplicates", dups == 0, f"{dups} duplicate series-month rows"))
    absent = sorted(set(series) - set(df["series_id"]))
    out.append(check("all_series_present", not absent, f"Missing series: {absent[:5]}"))
    gaps, short = [], []
    for sid, g in df.groupby("series_id"):
        expected = pd.date_range(g["date"].min(), g["date"].max(), freq="MS")
        if len(expected) != g["date"].nunique():
            gaps.append(sid)
        if g["date"].nunique() < min_months:
            short.append(sid)
    out.append(check("no_missing_months", not gaps, f"Months missing in: {gaps[:5]}"))
    out.append(check("enough_history", not short, f"Too short: {short[:5]}"))
    # 3. Statistical rule (soft): implausible month-to-month jumps
    s = df.sort_values(["series_id", "date"])
    jumps = np.log1p(s["value"].clip(lower=0)).groupby(s["series_id"]).diff().abs()
    n_big = int((jumps > schema["max_abs_log_change"]).sum())
    out.append(
        check(
            "plausible_monthly_change",
            n_big == 0,
            f"{n_big} very large monthly jumps",
            severity="WARNING",
        )
    )
    return out


def has_errors(results):
    return any(r["status"] == "ERROR" for r in results)


def save_report(results, path):
    from pathlib import Path

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(path, index=False)


if __name__ == "__main__":
    from src.common import load_config

    cfg = load_config()
    path = sys.argv[1] if len(sys.argv) > 1 else cfg["data"]["processed_file"]
    data = pd.read_csv(path, parse_dates=["date"])
    results = validate(data, cfg["series"], cfg["schema"])
    save_report(results, "reports/validation_report.csv")
    print(pd.DataFrame(results).to_string(index=False))
    if has_errors(results):
        sys.exit("Validation FAILED: data rejected. See reports/validation_report.csv")
    print("Validation passed.")
