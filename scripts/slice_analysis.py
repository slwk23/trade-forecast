"""Error slices for the selected run on validation: by flow, by series size, five worst series.
Writes reports/val_by_flow.csv, val_by_size.csv, worst_series.csv and two figures."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src.models.evaluate import score  # noqa: E402

run_dir = Path("models") / Path("models/selected.txt").read_text().strip()
val = pd.read_csv(run_dir / "val_forecasts.csv", parse_dates=["origin", "target_month"])
scales = pd.read_csv(run_dir / "mase_scales.csv", index_col=0).iloc[:, 0]
val["flow"] = val["series_id"].str.split(" | ", regex=False).str[-1]
score(val, scales, ["model", "flow", "horizon"]).to_csv("reports/val_by_flow.csv", index=False)

size = val.groupby("series_id")["actual"].mean()
band = pd.qcut(size, 3, labels=["small", "medium", "large"])
val["size_band"] = val["series_id"].map(band).astype(str)
score(val, scales, ["model", "size_band", "horizon"]).to_csv("reports/val_by_size.csv", index=False)

worst = score(val[val["model"] == "keras"], scales, ["series_id"]).nlargest(5, "MASE")
worst.to_csv("reports/worst_series.csv", index=False)
print(worst)

Path("reports/figures").mkdir(parents=True, exist_ok=True)
k = val[(val["model"] == "keras") & (val["horizon"] == 1)]
fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
for ax, sid in zip(axes, worst["series_id"].head(3), strict=False):
    g = k[k["series_id"] == sid].sort_values("target_month")
    ax.plot(g["target_month"], g["actual"], label="actual")
    ax.plot(g["target_month"], g["forecast"], label="forecast (h1)")
    ax.set_title(sid, fontsize=9)
axes[0].legend()
fig.tight_layout()
fig.savefig("reports/figures/actual_vs_forecast.png", dpi=150)
