"""Green / amber / red trust status for a forecast.

The rule uses only information known when the forecast is made:
  red    the series' latest year-over-year change is extreme (|z| above red_z)
         (a data-quality failure never gets this far: the batch job stops instead)
  amber  the series moves unusually (|z| above amber_z), or many series move unusually at once,
         or the model's recent forecasts missed (realised MASE above the limit for n months)
  green  otherwise
The levels amber_z and red_z are set on CALM validation months and then frozen.
"""

import numpy as np


def series_z(latest, year_ago, ref_mean, ref_std):
    """How many standard deviations the latest year-over-year log change is from normal."""
    yoy = np.log1p(latest) - np.log1p(year_ago)
    return float(abs((yoy - ref_mean) / ref_std))


def classify(z, trust_cfg, portfolio_alert=False, recent_miss=False):
    """Return (status, reason) for one forecast."""
    if z > trust_cfg["red_z"]:
        return "red", f"extreme change in this series (z = {z:.1f})"
    reasons = []
    if z > trust_cfg["amber_z"]:
        reasons.append(f"unusual change in this series (z = {z:.1f})")
    if portfolio_alert:
        reasons.append("many series are moving unusually at the same time")
    if recent_miss:
        reasons.append("recent forecasts missed by more than usual")
    if reasons:
        return "amber", "; ".join(reasons)
    return "green", "inputs look normal"
